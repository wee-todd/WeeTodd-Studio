import Darwin
import Foundation
import H3ChatDirector
import H3ChatProtocol

@main
enum Command {
    static func main() async {
        do {
            let benchmark = CommandLine.arguments.count == 4 && CommandLine.arguments.last == "--benchmark-hold"
            guard (CommandLine.arguments.count == 3 || benchmark), CommandLine.arguments[1] == "--request" else {
                throw ChatError("Usage: WeeToddH3Chat --request <file.json>")
            }
            let request = try ChatRequest.read(from: URL(fileURLWithPath: CommandLine.arguments[2]))
            if benchmark {
                _ = try await LocalDirector.direct(request, referenceURLs: request.referenceURLs, event: benchmarkEvent, retentionProbe: hold)
            } else {
                try emit(await LocalDirector.direct(request, referenceURLs: request.referenceURLs))
            }
        } catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(1)
        }
    }

    private static func emit(_ response: DirectorResponse) throws {
        let result = try H3DirectorPrompt.target(action: response.action, message: response.message, prompt: response.prompt)
        FileHandle.standardOutput.write(Data((result + "\n").utf8))
    }

    private static func benchmarkEvent(_ event: String) {
        let sample: [String: Any] = ["event": event, "uptimeNanoseconds": DispatchTime.now().uptimeNanoseconds]
        if let data = try? JSONSerialization.data(withJSONObject: sample) {
            FileHandle.standardError.write(data + Data([0x0a]))
        }
    }

    // Benchmark mode keeps one completed turn idle. A pipe allows an external sampler to
    // request the process's current physical footprint while the renderer is executing.
    private static func hold(_ response: DirectorResponse, retained: [String: Int]) throws {
        try emit(response)
        func sample(_ event: String) throws {
            var info = task_vm_info_data_t()
            var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.stride)
            let capacity = Int(count)
            let status = withUnsafeMutablePointer(to: &info) { pointer in
                pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            guard status == KERN_SUCCESS else { throw ChatError("Could not sample the process footprint.") }
            var result: [String: Any] = retained
            result["event"] = event
            result["pid"] = getpid()
            result["physicalBytes"] = info.phys_footprint
            result["peakPhysicalBytes"] = info.ledger_phys_footprint_peak
            FileHandle.standardError.write(try JSONSerialization.data(withJSONObject: result) + Data([0x0a]))
        }
        try sample("ready")
        while let line = readLine(), line != "release" {
            if line == "sample" { try sample("sample") }
        }
    }
}
