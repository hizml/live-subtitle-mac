// sccap — ScreenCaptureKit 系统音频采集器 v4（Picker 授权流）
// 两种授权路径：
//   默认：SCContentSharingPicker 系统选择器（用户勾选"屏幕+共享音频"即为授权，
//         绕开 TCC 屏幕录制开关，macOS 14+ 官方路径）
//   --direct：直接建流（依赖 TCC；终端/已授权环境用）
// 输出：stdout 上的 16kHz / mono / s16le 裸 PCM；诊断走 stderr
// 编译：swiftc -O -parse-as-library -o sccap sccap.swift

import Foundation
import AppKit
import ScreenCaptureKit
import CoreMedia

final class Coordinator: NSObject, NSApplicationDelegate, SCStreamOutput, SCStreamDelegate,
                         SCContentSharingPickerObserver {
    var rate = 16000
    var usePicker = true
    var stream: SCStream?

    var frames = 0
    var peak: Float = 0
    var lastReport = Date()
    var announced = false

    func report() {
        let now = Date()
        if now.timeIntervalSince(lastReport) >= 2.0 {
            FileHandle.standardError.write(
                "sccap: 流统计 frames=\(frames) peak=\(peak)\n".data(using: .utf8)!)
            lastReport = now
        }
    }

    // ─── 启动 ───
    func applicationDidFinishLaunching(_ n: Notification) {
        Task { await self.setup() }
    }

    @MainActor
    func setup() async {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                throw NSError(domain: "sccap", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "没有可用显示器"])
            }
            let cfg = SCStreamConfiguration()
            cfg.capturesAudio = true
            cfg.excludesCurrentProcessAudio = true
            cfg.sampleRate = rate
            cfg.channelCount = 1
            cfg.queueDepth = 5
            cfg.showsCursor = false
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let filter = SCContentFilter(display: display,
                                         excludingApplications: [], exceptingWindows: [])
            let s = SCStream(filter: filter, configuration: cfg, delegate: self)
            try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: DispatchQueue(label: "sccap.audio"))
            stream = s
            setvbuf(stdout, nil, _IONBF, 0)

            if usePicker {
                let picker = SCContentSharingPicker.shared
                picker.add(self)
                var pcfg = SCContentSharingPickerConfiguration()
                pcfg.allowedPickerModes = .singleDisplay
                picker.setConfiguration(pcfg, for: s)
                // 后台(附属)应用渲染不出系统面板 → 临时升级为常规应用并激活
                NSApp.setActivationPolicy(.regular)
                NSApp.activate(ignoringOtherApps: true)
                picker.present(for: s)
                FileHandle.standardError.write(
                    "sccap: 已弹系统选择器，等用户勾选（选屏幕 + 共享音频）…\n".data(using: .utf8)!)
            } else {
                try await s.startCapture()
                announce()
            }
        } catch {
            FileHandle.standardError.write(
                "sccap: 启动失败: \(error.localizedDescription)\n".data(using: .utf8)!)
            exit(1)
        }
    }

    func announce() {
        if !announced {
            announced = true
            FileHandle.standardError.write(
                "sccap: 采集中… rate=\(rate) Ctrl-C 退出\n".data(using: .utf8)!)
        }
    }

    // ─── 选择器回调（用户操作结果）───
    func contentSharingPicker(_ picker: SCContentSharingPicker,
                              didUpdateWith filter: SCContentFilter,
                              for stream: SCStream?) {
        FileHandle.standardError.write("sccap: 用户已确认共享内容\n".data(using: .utf8)!)
        DispatchQueue.main.async { NSApp.setActivationPolicy(.accessory) }   // 退回后台，Dock 图标消失
        Task {
            do {
                if let s = stream ?? self.stream {
                    try await s.updateContentFilter(filter)
                    try await s.startCapture()
                    announce()
                }
            } catch {
                FileHandle.standardError.write(
                    "sccap: 应用选择失败: \(error.localizedDescription)\n".data(using: .utf8)!)
                exit(1)
            }
        }
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        FileHandle.standardError.write("sccap: 用户取消了共享\n".data(using: .utf8)!)
        exit(1)
    }

    func contentSharingPickerStartDidFailWithError(_ error: Error) {
        FileHandle.standardError.write(
            "sccap: 选择器启动失败: \(error.localizedDescription)\n".data(using: .utf8)!)
        exit(1)
    }

    // ─── 流回调 ───
    func stream(_ stream: SCStream, didStopWithError error: Error) {
        FileHandle.standardError.write(
            "sccap: stream 停止: \(error.localizedDescription)\n".data(using: .utf8)!)
        exit(1)   // Python 守护循环会拉起新进程（记忆的选择会自动续用）
    }

    // ─── 音频数据 ───
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .audio, CMSampleBufferIsValid(sampleBuffer) else { return }
        var list = AudioBufferList()
        var block: CMBlockBuffer?
        let st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &list,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &block)
        guard st == noErr else { return }

        let nBuffers = Int(list.mNumberBuffers)
        withUnsafePointer(to: &list.mBuffers) { bp in
            let bufs = UnsafeRawPointer(bp).assumingMemoryBound(to: AudioBuffer.self)
            for i in 0..<nBuffers {
                let buf = bufs[i]
                guard let data = buf.mData, buf.mDataByteSize > 0 else { continue }
                let n = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
                data.withMemoryRebound(to: Float.self, capacity: n) { fp in
                    var p: Float = 0
                    for j in 0..<n { let a = abs(fp[j]); if a > p { p = a } }
                    if p > peak { peak = p }
                    frames += n
                    var out = [Int16](repeating: 0, count: n)
                    for j in 0..<n {
                        let v = max(-1.0, min(1.0, fp[j]))
                        out[j] = Int16(v >= 0 ? v * 32767.0 : v * 32768.0)
                    }
                    out.withUnsafeBytes { raw in
                        _ = fwrite(raw.baseAddress, 1, n * 2, stdout)
                    }
                }
            }
        }
        fflush(stdout)
        report()
    }
}

@main
struct SCcap {
    static func main() {
        var args = Array(CommandLine.arguments.dropFirst())
        var rate = 16000
        var direct = false
        while !args.isEmpty {
            switch args.removeFirst() {
            case "--rate":   rate = Int(args.removeFirst()) ?? 16000
            case "--direct": direct = true
            default: break
            }
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let c = Coordinator()
        c.rate = rate
        c.usePicker = !direct
        app.delegate = c
        app.run()
    }
}
