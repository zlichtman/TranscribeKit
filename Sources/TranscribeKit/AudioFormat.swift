/// The one audio format the models take: mono float32 samples at 16 kHz. Every part of the package reads the
/// sample rate from here.
package enum AudioFormat {
    /// Samples per second, in hertz.
    package static let sampleRate = 16_000
}
