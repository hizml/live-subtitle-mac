// English Parakeet EOU 120M or Unified 0.6B 70/2/2 Core ML exports (FluidInference).
// A private child of the app. No microphone access, network or transcript log.
import CoreML
import Foundation

private enum Fault: Error { case shape, truncated, command }
private func empty(_ shape: [NSNumber], _ value: Int? = nil) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: shape, dataType: value == nil ? .float32 : .int32)
    memset(a.dataPointer, 0, a.count * 4)
    if let v = value { a[0] = NSNumber(value: v) }
    return a
}

private func output(_ result: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
    guard let a = result.featureValue(for: name)?.multiArrayValue else { throw Fault.shape }
    return a
}

private final class Stream {
    let encoder, predictor, joint: MLModel
    let mel, step: MLMultiArray
    let unified: Bool
    private var validMelFrames = 0
    private var blank: Int { unified ? 1024 : 1026 }
    var cache = [String: MLMultiArray]()
    var state = [String: MLMultiArray]()
    var prediction: MLFeatureProvider?

    init(root: URL, cpu: Bool, unified: Bool) throws {
        self.unified = unified
        mel = try empty(unified ? [1,128,593] : [1,128,17])
        step = try empty(unified ? [1,1024,1] : [1,512,1])
        let config = MLModelConfiguration()
        // GPU is reserved for MLX. Core ML may use CPU for unsupported operators.
        config.computeUnits = cpu ? .cpuOnly : .cpuAndNeuralEngine
        func model(_ name: String) throws -> MLModel {
            try MLModel(contentsOf: root.appendingPathComponent(name + ".mlmodelc"), configuration: config)
        }
        encoder = try model(unified ? "parakeet_unified_encoder_streaming_70_2_2_int8" : "streaming_encoder")
        // The tiny recurrent network and greedy decisions are latency-sensitive.
        config.computeUnits = .cpuOnly
        predictor = try model(unified ? "parakeet_unified_decoder" : "decoder")
        joint = try model(unified ? "parakeet_unified_joint_decision_single_step" : "joint_decision")
        try reset()
    }

    func reset() throws {
        if unified {
            validMelFrames = 0
            cache = ["mel": mel, "mel_length": try empty([1],0)]
        } else {
            cache = ["audio_signal": mel, "audio_length": try empty([1],17),
                     "pre_cache": try empty([1,128,16]), "cache_last_channel": try empty([17,1,70,512]),
                     "cache_last_time": try empty([17,1,512,8]), "cache_last_channel_len": try empty([1],0)]
        }
        let shape: [NSNumber] = unified ? [2,1,640] : [1,1,640]
        state = ["targets": try empty([1,1],blank), "target_length": try empty([1],1),
                 "h_in": try empty(shape), "c_in": try empty(shape)]
        prediction = nil
    }

    // Unified also returns sorted logits. If the model is almost tied
    // between advancing the clock and starting a token, prefer the token.
    // Never bias a second emission in the same frame. Older exports that
    // omit the optional outputs still use the original greedy decision.
    private func token(_ y: MLFeatureProvider, first: Bool) throws -> Int {
        let best = try output(y, "token_id")[0].intValue
        guard unified, first, best == blank,
              let probability = y.featureValue(for: "token_prob")?.multiArrayValue,
              probability.count > 0, probability[0].floatValue < 0.6,
              let ids = y.featureValue(for: "top_k_ids")?.multiArrayValue,
              let scores = y.featureValue(for: "top_k_logits")?.multiArrayValue,
              ids.count >= 2, scores.count >= 2, ids[0].intValue == blank
        else { return best }
        let gap = scores[0].floatValue - scores[1].floatValue
        let alternative = ids[1].intValue
        return (0..<0.25).contains(gap) && (1..<blank).contains(alternative) ? alternative : best
    }

    func decode() throws -> [Int] {
        if unified {
            // 320 ms initially, then 160 ms per update. Features are left-aligned
            // in a 5920 ms window. The final centred STFT frame is padding.
            validMelFrames = validMelFrames == 0 ? 32 : min(592, validMelFrames + 16)
            cache["mel_length"]?[0] = NSNumber(value: validMelFrames)
        }
        let result = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: cache))
        let encoded: MLMultiArray
        let frames: Range<Int>
        if unified {
            encoded = try output(result, "encoder")
            let n = try output(result, "encoder_length")[0].intValue
            guard encoded.shape == [1,1024,75], n == validMelFrames / 8, n >= 4 else { throw Fault.shape }
            // 70/2/2: keep both 80 ms lookahead frames. The first window
            // and every subsequent hop commit exactly two central frames.
            // Decoding a speculative third frame can lose whole phrases.
            frames = (n - 4)..<(n - 2)
        } else {
            for name in ["pre_cache","cache_last_channel","cache_last_time","cache_last_channel_len"] {
                cache[name] = try output(result, "new_" + name)
            }
            encoded = try output(result, "encoded_output")
            guard encoded.shape == [1,512,2] else { throw Fault.shape }
            frames = 0..<2
        }
        guard encoded.dataType == .float32 else { throw Fault.shape }
        let src = encoded.dataPointer.assumingMemoryBound(to: Float.self)
        let dst = step.dataPointer.assumingMemoryBound(to: Float.self)
        let strides = encoded.strides.map { $0.intValue }
        var tokens = [Int]()
        for t in frames {
            for k in 0..<step.count { dst[k] = src[k * strides[1] + t * strides[2]] }
            for attempt in 0..<(unified ? 10 : 2) {
                // An RNN-T blank advances time without changing recurrent state.
                if prediction == nil {
                    prediction = try predictor.prediction(from: MLDictionaryFeatureProvider(dictionary: state))
                }
                guard let pred = prediction else { throw Fault.shape }
                let input = ["encoder_step": step, "decoder_step": try output(pred, "decoder")]
                let y = try joint.prediction(from: MLDictionaryFeatureProvider(dictionary: input))
                let id = try token(y, first: attempt == 0)
                if id == blank { break }
                if !unified && id == 1024 { return tokens + [id] }
                tokens.append(id)
                state["h_in"] = try output(pred,"h_out")
                state["c_in"] = try output(pred,"c_out")
                state["targets"]?[0] = NSNumber(value:id)
                prediction = nil
            }
        }
        return tokens
    }
}

@main struct Recognizer {
    static func main() {
        do {
            let args = CommandLine.arguments
            let flags = Set(args.dropFirst(2))
            guard args.count == 2 + flags.count, flags.isSubset(of: ["--cpu", "--unified"]) else {
                throw Fault.command
            }
            let stream = try Stream(root: URL(fileURLWithPath: args[1]), cpu: flags.contains("--cpu"),
                                    unified: flags.contains("--unified"))
            // Warm up before capture. Protocol replies are one line per request.
            _ = try stream.decode()
            try stream.reset()
            print("ready")
            fflush(stdout)
            while true {
                let op = getchar()
                if op == EOF { return }
                try autoreleasepool {
                    if op == 82 {  // R: new audio session
                        try stream.reset()
                        print("ok")
                    } else if op == 70 {  // F: 128 x 17 (EOU) or 128 x 593 (Unified), Float32
                        let n = stream.mel.count
                        guard fread(stream.mel.dataPointer,4,n,stdin) == n else { throw Fault.truncated }
                        let start = DispatchTime.now().uptimeNanoseconds
                        let ids = try stream.decode()
                        let end = DispatchTime.now().uptimeNanoseconds
                        print(start, end, ids.map(String.init).joined(separator:" "))
                    } else { throw Fault.command }
                    fflush(stdout)
                }
            }
        } catch {
            FileHandle.standardError.write(Data("Core ML ASR failed: \(error)\n".utf8))
            exit(1)
        }
    }
}
