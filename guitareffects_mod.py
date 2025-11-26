
import numpy as np
import os
import pydub

class GEcore:
    def __init__(self):
        self.framerate = None
        self.signal = None

    def read_audiofile(self, filepath):
        filename, file_ext = os.path.splitext(filepath)
        audiofile = pydub.AudioSegment.from_file(filepath, file_ext)
        self.framerate = audiofile.frame_rate
        channels = []
        songdata = np.frombuffer(audiofile._data, np.int16)
        for chn in range(audiofile.channels):
            channels.append(songdata[chn::audiofile.channels])
        self.signal = np.sum(channels, axis=0) / len(channels)
        self.signal = self.norm_signal(self.signal)

    def norm_signal(self, input_signal):
        return input_signal / np.max(np.abs(input_signal))

    def delay(self, input_signal, delaytime=300, gain=0.5):
        num = int(delaytime * 1e-3 * self.framerate)
        delaysig = np.roll(input_signal, num)
        delaysig[:num] = 0
        return self.norm_signal(input_signal + gain * delaysig)

    def flanger(self, input_signal, maxdelay_ms=None, fflanger=None, gain=None):
    # Randomize parameters if not provided
        maxdelay_ms = maxdelay_ms or np.random.uniform(1.0, 10.0)  # 1–10 ms
        fflanger = fflanger or np.random.uniform(0.1, 0.5)          # LFO 0.1–0.5 Hz
        gain = gain or np.random.uniform(0.3, 0.7)                  # Mix gain
    
        max_delay_samples = int(maxdelay_ms * 1e-3 * self.framerate)
        output_signal = np.zeros(len(input_signal))
    
        for n in range(len(input_signal)):
        # Variable delay in samples (sweeping LFO)
            delay = int((max_delay_samples / 2) * (1 + np.sin(2 * np.pi * fflanger * n / self.framerate)))
            delayed_sample = input_signal[n - delay] if n - delay >= 0 else 0
            output_signal[n] = input_signal[n] + gain * delayed_sample
    
        return self.norm_signal(output_signal)

    def overdrive(self, input_signal, th=0.4):
        output_signal = np.zeros(len(input_signal))
        for n in range(len(input_signal)):
            if np.abs(input_signal[n]) < th:
                output_signal[n] = 2 * input_signal[n]
            elif np.abs(input_signal[n]) < 2 * th:
                s = input_signal[n]
                output_signal[n] = (3 - (2 - 3 * np.abs(s))**2) / 3 * np.sign(s)
            else:
                output_signal[n] = np.sign(input_signal[n])
        return self.norm_signal(output_signal)

    def distortion(self, input_signal, alph=2.0):
        q = np.sign(input_signal)
        return self.norm_signal(q * (1 - np.exp(-alph * q * input_signal)))

    def tremolo(self, input_signal, alph=0.5, modfreq=5.0):
        trem = 1 + alph * np.sin(2 * np.pi * modfreq * np.arange(len(input_signal)) / self.framerate)
        return self.norm_signal(trem * input_signal)

    def wahwah(self, input_signal, damp=0.3, minf=500, maxf=3000, wahf=2000):
        output_signal = np.zeros(len(input_signal))
        outh = np.zeros(len(input_signal))
        outl = np.zeros(len(input_signal))
        delta = wahf / self.framerate
        centerf = np.concatenate((np.arange(minf, maxf, delta), np.arange(maxf, minf, -delta)))
        while len(centerf) < len(input_signal):
            centerf = np.concatenate((centerf, centerf))
        centerf = centerf[:len(input_signal)]
        f1 = 2 * np.sin(np.pi * centerf[0] / self.framerate)
        outh[0] = input_signal[0]
        output_signal[0] = f1 * outh[0]
        outl[0] = f1 * output_signal[0]
        for n in range(1, len(input_signal)):
            outh[n] = input_signal[n] - outl[n - 1] - 2 * damp * output_signal[n - 1]
            output_signal[n] = f1 * outh[n] + output_signal[n - 1]
            outl[n] = f1 * output_signal[n] + outl[n - 1]
            f1 = 2 * np.sin(np.pi * centerf[n] / self.framerate)
        return self.norm_signal(output_signal)

    def octaveup(self, input_signal, gain=0.5):
        return self.norm_signal(input_signal + gain * np.abs(input_signal))
