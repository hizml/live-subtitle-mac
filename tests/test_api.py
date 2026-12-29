"""API 翻译模式（对着本地 OpenAI 格式桩服务器测，不碰真实服务商）"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import requests
from livesub.engines import ApiTranslator


class Stub(BaseHTTPRequestHandler):
    reject = ()            # 请求体里出现这些字段就回 400（模拟严格按规范的服务商）
    seen = []

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        Stub.seen.append({'auth': self.headers.get('Authorization'), 'req': req})
        bad = [k for k in Stub.reject if k in req]
        if bad:
            self._json(400, {'error': {'message': f'Unrecognized request argument supplied: {bad[0]}'}})
            return
        text = req['messages'][-1]['content']
        reply = f'【接口译文】{text}'
        if 'chat_template_kwargs' not in req:
            reply = '<think>直译即可。</think>' + reply     # 没关思考时模型先输出一段推理
        self._json(200, {'choices': [{'message': {'role': 'assistant', 'content': reply}}]})


@pytest.fixture
def endpoint():
    srv = HTTPServer(('127.0.0.1', 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Stub.seen, Stub.reject = [], ()
    yield f'http://127.0.0.1:{srv.server_address[1]}/v1'
    srv.shutdown()
    srv.server_close()


def test_standard_provider_gets_translation(endpoint):
    t = ApiTranslator(endpoint, key='sk-test', model='stub-translator')
    assert t('Hello world.') == '【接口译文】Hello world.'
    sent = Stub.seen[0]
    assert sent['auth'] == 'Bearer sk-test'
    r = sent['req']
    assert r['model'] == 'stub-translator' and r['temperature'] == 0
    assert r['messages'][0]['role'] == 'system' and r['messages'][1]['content'] == 'Hello world.'
    assert r['chat_template_kwargs'] == {'enable_thinking': False}


def test_strict_provider_retries_once_without_extra_field(endpoint):
    """严格按 OpenAI 规范的服务商拒收 chat_template_kwargs：旧版每句都 400、整段翻不出来"""
    Stub.reject = ('chat_template_kwargs',)
    t = ApiTranslator(endpoint, model='stub-translator')
    assert t('First sentence.') == '【接口译文】First sentence.'   # 推理段被清洗掉
    assert t('Second one.') == '【接口译文】Second one.'
    with_extra = [s for s in Stub.seen if 'chat_template_kwargs' in s['req']]
    assert len(with_extra) == 1            # 只在第一次撞墙，之后不再带着它
    assert len(Stub.seen) == 3             # 撞墙重试 1 次 + 第二句 1 次


def test_other_client_errors_are_not_masked(endpoint):
    """别的 400 不能被当成"字段不认"无限重试：照常抛出，由管线走兜底"""
    Stub.reject = ('max_tokens',)
    t = ApiTranslator(endpoint, model='stub-translator')
    with pytest.raises(requests.HTTPError):
        t('Hello.')
    assert len(Stub.seen) == 1
