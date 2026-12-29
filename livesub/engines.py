"""本地语音识别（mlx-audio）与翻译（mlx-lm）。"""

import os
import re
import time


class ASR:
    def __init__(self, model_id):
        t0 = time.time()
        from mlx_audio.stt.utils import load_model
        self.model = load_model(model_id)
        print(f'[asr] Qwen3-ASR 就绪 ({time.time()-t0:.1f}s)', flush=True)

        self._language = None
        self._can_resume = type(self.model).__module__.endswith('.qwen3_asr.qwen3_asr')

    def _resume(self, pcm, prefix):
        """Qwen3-ASR (mlx-audio 0.5) 用已定稿的句子做一次批量预填充。
        每拍重编音频，保留整窗上下文，只逐词解码新内容。不能跨音频窗复用 KV。
        """
        import mlx.core as mx
        from mlx_audio.lm.generate import generate_step
        m = getattr(self.model, "_model", self.model)
        features, mask, count = m._preprocess_audio(pcm)
        prompt = m._build_prompt(count, self._language)
        ids = m._tokenizer.encode(prefix, add_special_tokens=False)
        prompt = mx.concatenate([prompt, mx.array([ids], dtype=prompt.dtype)], axis=1)
        embeddings = m._build_inputs_embeds(prompt, m.get_audio_features(features, mask))
        eos = m._eos_token_ids()
        tail = []
        for token, _ in generate_step(prompt=prompt[0], input_embeddings=embeddings[0],
                                      model=m, max_tokens=512):
            if int(token) in eos:
                break
            tail.append(int(token))
        return prefix + m._tokenizer.decode(tail, skip_special_tokens=True)

    def recognize(self, pcm, prefix):
        if prefix and self._can_resume and self._language:
            try:
                return self._resume(pcm, prefix).strip()
            except Exception as exc:
                self._can_resume = False
                print(f'[asr] 转用完整识别 ({type(exc).__name__})', flush=True)
        return self(pcm)

    def __call__(self, seg_f32):
        out = self.model.generate(seg_f32)
        langs = getattr(out, 'language', None)
        self._language = langs[0] if isinstance(langs, list) and langs else None
        text = (out.text if hasattr(out, 'text') else str(out)).strip()
        # 幻觉过滤：仅"全串同一字符反复"才算（set<=2 会误伤中文短句如"好。"）
        if text and len(text) >= 3 and len(set(text)) == 1:
            return ''
        return text


class Translator:
    def __init__(self, path, target='Chinese'):
        t0 = time.time()
        from mlx_lm import load
        self.model, self.tokenizer = load(path)
        self.target = target
        print(f'[mt] 翻译模型就绪: {os.path.basename(path)} ({time.time()-t0:.1f}s)', flush=True)

    def _instruction(self):
        return '翻译成中文：' if self.target == 'Chinese' else f'Translate to {self.target}:'

    def _prompt(self, text):
        instruction = self._instruction()
        msgs = [{'role': 'user', 'content': f'{instruction}\n\n{text}'}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)

    def __call__(self, text, *, on_prefix=None):
        from mlx_lm import generate, stream_generate
        prompt = self._prompt(text)
        # CJK 按字符计（空白分词会把中文长句当 1-2 词 → max_tokens 截断译文）
        n_units = max(len(text.split()), len(text) // 2, 1)
        limit = min(768, 80 + int(n_units * 2.5))
        if on_prefix is None:
            resp = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=limit)
        else:
            resp = ''
            for part in stream_generate(self.model, self.tokenizer, prompt=prompt, max_tokens=limit):
                resp += part.text
                if part.text and not part.finish_reason and '<' not in resp:
                    on_prefix(resp.strip())
        # max_tokens 截断可能砍在 </think> 前——未闭合也要清干净
        return re.sub(r'<think>.*?(?:</think>|$)', '', resp, flags=re.S).strip()


class HyTranslator(Translator):
    def __init__(self, path, target='Chinese'):
        super().__init__(path, target)
        # Hy-MT3 leaves lazy MLX tensors tied to the loader thread's stream.
        # Materialize them here before the first request on a different thread.
        self('Hello.')

    def _instruction(self):
        if self.target == 'Chinese':
            return '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：'
        return f'Translate the following text into {self.target}. Output the translation only:'
