#import <Foundation/Foundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudio/CoreAudio.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <math.h>

typedef struct {
    double sampleRate;
    double bpm;
    double currentSample;
    Boolean isPlaying;
    Boolean stateChanged;
    uint64_t beatCalls;
    uint64_t musicalCalls;
    uint64_t transportCalls;
    uint64_t transport2Calls;
} HostTransportState;

static OSStatus MyGetBeatAndTempo(void *inHostUserData,
                                  Float64 *outCurrentBeat,
                                  Float64 *outCurrentTempo) {
    HostTransportState *st = (HostTransportState *)inHostUserData;
    st->beatCalls++;
    double sec = st->currentSample / st->sampleRate;
    double beat = sec * (st->bpm / 60.0);
    if (outCurrentBeat) *outCurrentBeat = beat;
    if (outCurrentTempo) *outCurrentTempo = st->bpm;
    return noErr;
}

static OSStatus MyGetMusicalTimeLocation(void *inHostUserData,
                                         UInt32 *outDeltaSampleOffsetToNextBeat,
                                         Float32 *outTimeSig_Numerator,
                                         UInt32 *outTimeSig_Denominator,
                                         Float64 *outCurrentMeasureDownBeat) {
    HostTransportState *st = (HostTransportState *)inHostUserData;
    st->musicalCalls++;
    double samplesPerBeat = st->sampleRate * 60.0 / st->bpm;
    double beat = st->currentSample / samplesPerBeat;
    double nextBeat = floor(beat) + 1.0;
    double deltaSamples = (nextBeat - beat) * samplesPerBeat;
    if (outDeltaSampleOffsetToNextBeat) *outDeltaSampleOffsetToNextBeat = (UInt32)deltaSamples;
    if (outTimeSig_Numerator) *outTimeSig_Numerator = 4.0f;
    if (outTimeSig_Denominator) *outTimeSig_Denominator = 4;
    if (outCurrentMeasureDownBeat) *outCurrentMeasureDownBeat = floor(beat / 4.0) * 4.0;
    return noErr;
}

static OSStatus MyGetTransportState(void *inHostUserData,
                                    Boolean *outIsPlaying,
                                    Boolean *outTransportStateChanged,
                                    Float64 *outCurrentSampleInTimeLine,
                                    Boolean *outIsCycling,
                                    Float64 *outCycleStartBeat,
                                    Float64 *outCycleEndBeat) {
    HostTransportState *st = (HostTransportState *)inHostUserData;
    st->transportCalls++;
    if (outIsPlaying) *outIsPlaying = st->isPlaying;
    if (outTransportStateChanged) *outTransportStateChanged = st->stateChanged;
    if (outCurrentSampleInTimeLine) *outCurrentSampleInTimeLine = st->currentSample;
    if (outIsCycling) *outIsCycling = false;
    if (outCycleStartBeat) *outCycleStartBeat = 0.0;
    if (outCycleEndBeat) *outCycleEndBeat = 0.0;
    return noErr;
}

static OSStatus MyGetTransportState2(void *inHostUserData,
                                     Boolean *outIsPlaying,
                                     Boolean *outIsRecording,
                                     Boolean *outTransportStateChanged,
                                     Float64 *outCurrentSampleInTimeLine,
                                     Boolean *outIsCycling,
                                     Float64 *outCycleStartBeat,
                                     Float64 *outCycleEndBeat) {
    HostTransportState *st = (HostTransportState *)inHostUserData;
    st->transport2Calls++;
    if (outIsPlaying) *outIsPlaying = st->isPlaying;
    if (outIsRecording) *outIsRecording = false;
    if (outTransportStateChanged) *outTransportStateChanged = st->stateChanged;
    if (outCurrentSampleInTimeLine) *outCurrentSampleInTimeLine = st->currentSample;
    if (outIsCycling) *outIsCycling = false;
    if (outCycleStartBeat) *outCycleStartBeat = 0.0;
    if (outCycleEndBeat) *outCycleEndBeat = 0.0;
    return noErr;
}

static void write_wav_float32_mono(const char *path, const float *samples, uint32_t numSamples, uint32_t sampleRate) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "ERROR: Failed to open WAV output: %s\n", path);
        return;
    }
    uint32_t dataSize = numSamples * sizeof(float);
    uint32_t riffSize = 36 + dataSize;
    uint16_t audioFormat = 3; // IEEE float
    uint16_t numChannels = 1;
    uint32_t byteRate = sampleRate * numChannels * sizeof(float);
    uint16_t blockAlign = numChannels * sizeof(float);
    uint16_t bitsPerSample = 32;
    uint32_t fmtChunkSize = 16;

    fwrite("RIFF", 1, 4, f);
    fwrite(&riffSize, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    fwrite(&fmtChunkSize, 4, 1, f);
    fwrite(&audioFormat, 2, 1, f);
    fwrite(&numChannels, 2, 1, f);
    fwrite(&sampleRate, 4, 1, f);
    fwrite(&byteRate, 4, 1, f);
    fwrite(&blockAlign, 2, 1, f);
    fwrite(&bitsPerSample, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&dataSize, 4, 1, f);
    fwrite(samples, sizeof(float), numSamples, f);
    fclose(f);
}

static void inspect_class_info(NSDictionary *dict, const char *label) {
    printf("=== ClassInfo (%s) ===\n", label);
    if (!dict) {
        printf("  (null)\n");
        return;
    }
    for (id key in [dict allKeys]) {
        id val = dict[key];
        if ([val isKindOfClass:[NSData class]]) {
            NSData *d = (NSData *)val;
            NSString *preview = [[NSString alloc] initWithBytes:d.bytes
                                                         length:MIN(d.length, (NSUInteger)300)
                                                       encoding:NSUTF8StringEncoding];
            if (preview) {
                printf("  key=%s : NSData(len=%lu) utf8_prefix=%s\n",
                       [[key description] UTF8String],
                       (unsigned long)d.length,
                       [preview UTF8String]);
            } else {
                const uint8_t *b = (const uint8_t *)d.bytes;
                printf("  key=%s : NSData(len=%lu) hex_prefix=",
                       [[key description] UTF8String], (unsigned long)d.length);
                for (NSUInteger i = 0; i < MIN(d.length, (NSUInteger)32); i++) {
                    printf("%02x", b[i]);
                }
                printf("\n");
            }
        } else {
            printf("  key=%s : %s = %s\n",
                   [[key description] UTF8String],
                   [NSStringFromClass([val class]) UTF8String],
                   [[val description] UTF8String]);
        }
    }
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const char *svpPath = NULL;
        const char *outWavPath = NULL;
        double durationSec = 10.0;
        double bpm = 120.0;
        double warmupSec = 4.0;
        int inspectOnly = 0;
        int realtimeSleep = 0;
        int offlineRender = 0;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--svp") == 0 && i + 1 < argc) {
                svpPath = argv[++i];
            } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
                outWavPath = argv[++i];
            } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
                durationSec = atof(argv[++i]);
            } else if (strcmp(argv[i], "--bpm") == 0 && i + 1 < argc) {
                bpm = atof(argv[++i]);
            } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
                warmupSec = atof(argv[++i]);
            } else if (strcmp(argv[i], "--inspect-only") == 0) {
                inspectOnly = 1;
            } else if (strcmp(argv[i], "--realtime") == 0) {
                realtimeSleep = 1;
            } else if (strcmp(argv[i], "--offline") == 0) {
                offlineRender = 1;
            }
        }

        AudioComponentDescription desc = {0};
        desc.componentType = 'aumu';
        desc.componentSubType = 'SVS2';
        desc.componentManufacturer = 'Dtnc';

        AudioComponent comp = AudioComponentFindNext(NULL, &desc);
        if (!comp) {
            fprintf(stderr, "ERROR: AudioComponent aumu/SVS2/Dtnc not found!\n");
            return 1;
        }

        AudioUnit au = NULL;
        OSStatus status = AudioComponentInstanceNew(comp, &au);
        if (status != noErr || !au) {
            fprintf(stderr, "ERROR: AudioComponentInstanceNew failed: %d\n", (int)status);
            return 1;
        }
        printf("Instantiated aumu/SVS2/Dtnc successfully.\n");

        // Inspect default ClassInfo right after instantiation
        CFPropertyListRef classInfoRef = NULL;
        UInt32 propSize = sizeof(classInfoRef);
        status = AudioUnitGetProperty(au, kAudioUnitProperty_ClassInfo,
                                      kAudioUnitScope_Global, 0,
                                      &classInfoRef, &propSize);
        NSDictionary *origClassInfo = nil;
        if (status == noErr && classInfoRef) {
            origClassInfo = (__bridge_transfer NSDictionary *)classInfoRef;
            inspect_class_info(origClassInfo, "initial");
        } else {
            printf("Initial GetProperty(ClassInfo) returned status=%d\n", (int)status);
        }

        if (inspectOnly) {
            AudioComponentInstanceDispose(au);
            return 0;
        }

        const double sampleRate = 48000.0;
        const UInt32 maxFrames = 512;

        // Set stream format (48kHz stereo non-interleaved float32)
        AudioStreamBasicDescription asbd = {0};
        asbd.mSampleRate = sampleRate;
        asbd.mFormatID = kAudioFormatLinearPCM;
        asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
        asbd.mBytesPerPacket = sizeof(Float32);
        asbd.mFramesPerPacket = 1;
        asbd.mBytesPerFrame = sizeof(Float32);
        asbd.mChannelsPerFrame = 2;
        asbd.mBitsPerChannel = 32;

        status = AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat,
                                      kAudioUnitScope_Output, 0,
                                      &asbd, sizeof(asbd));
        printf("Set StreamFormat (Output): status=%d\n", (int)status);

        status = AudioUnitSetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice,
                                      kAudioUnitScope_Global, 0,
                                      &maxFrames, sizeof(maxFrames));
        printf("Set MaximumFramesPerSlice=%u: status=%d\n", (unsigned)maxFrames, (int)status);

        if (offlineRender) {
            UInt32 offlineVal = 1;
            status = AudioUnitSetProperty(au, kAudioUnitProperty_OfflineRender,
                                          kAudioUnitScope_Global, 0,
                                          &offlineVal, sizeof(offlineVal));
            printf("Set OfflineRender=1: status=%d\n", (int)status);
        }

        // Register HostCallbacks
        HostTransportState hostState = {0};
        hostState.sampleRate = sampleRate;
        hostState.bpm = bpm;
        hostState.currentSample = 0.0;
        hostState.isPlaying = false;
        hostState.stateChanged = false;

        HostCallbackInfo cbInfo = {0};
        cbInfo.hostUserData = &hostState;
        cbInfo.beatAndTempoProc = MyGetBeatAndTempo;
        cbInfo.musicalTimeLocationProc = MyGetMusicalTimeLocation;
        cbInfo.transportStateProc = MyGetTransportState;
        cbInfo.transportStateProc2 = MyGetTransportState2;

        status = AudioUnitSetProperty(au, kAudioUnitProperty_HostCallbacks,
                                      kAudioUnitScope_Global, 0,
                                      &cbInfo, sizeof(cbInfo));
        printf("Set HostCallbacks: status=%d\n", (int)status);

        // Initialize AU
        status = AudioUnitInitialize(au);
        if (status != noErr) {
            fprintf(stderr, "ERROR: AudioUnitInitialize failed: %d\n", (int)status);
            AudioComponentInstanceDispose(au);
            return 1;
        }
        printf("AudioUnitInitialize OK.\n");

        Float64 latencySec = 0.0;
        UInt32 latSize = sizeof(latencySec);
        if (AudioUnitGetProperty(au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &latencySec, &latSize) == noErr) {
            printf("AU Latency: %.6f s\n", latencySec);
        }

        // Load SVP if provided
        if (svpPath) {
            NSData *rawSvpData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:svpPath]];
            if (!rawSvpData) {
                fprintf(stderr, "ERROR: Cannot read SVP file: %s\n", svpPath);
                return 1;
            }
            // Strip trailing NUL bytes if any
            NSUInteger len = rawSvpData.length;
            const uint8_t *bytes = (const uint8_t *)rawSvpData.bytes;
            while (len > 0 && bytes[len - 1] == 0) len--;
            NSString *svpString = [[NSString alloc] initWithBytes:bytes length:len encoding:NSUTF8StringEncoding];
            if (!svpString) {
                fprintf(stderr, "ERROR: SVP file is not valid UTF-8\n");
                return 1;
            }

            // Detect how jucePluginState is structured in initial ClassInfo
            NSMutableDictionary *newInfo = origClassInfo ? [origClassInfo mutableCopy] : [NSMutableDictionary dictionary];
            NSData *origJuceState = origClassInfo[@"jucePluginState"];
            NSData *newJuceState = nil;

            if (origJuceState && [origJuceState isKindOfClass:[NSData class]]) {
                NSError *jsonErr = nil;
                id parsed = [NSJSONSerialization JSONObjectWithData:origJuceState options:0 error:&jsonErr];
                if ([parsed isKindOfClass:[NSDictionary class]] && parsed[@"projectContent"] != nil) {
                    NSMutableDictionary *wrapper = [parsed mutableCopy];
                    wrapper[@"projectPath"] = [NSString stringWithUTF8String:svpPath];
                    wrapper[@"projectContent"] = svpString;
                    newJuceState = [NSJSONSerialization dataWithJSONObject:wrapper options:0 error:&jsonErr];
                    printf("Wrapped SVP into jucePluginState JSON (projectPath + projectContent, %lu bytes).\n",
                           (unsigned long)newJuceState.length);
                } else {
                    // Check if origJuceState has a 4-byte or JUCE header, or raw JSON
                    NSDictionary *wrapper = @{
                        @"projectPath": [NSString stringWithUTF8String:svpPath],
                        @"projectContent": svpString,
                    };
                    newJuceState = [NSJSONSerialization dataWithJSONObject:wrapper options:0 error:&jsonErr];
                    printf("Default-wrapped SVP into jucePluginState JSON (%lu bytes).\n",
                           (unsigned long)newJuceState.length);
                }
            } else {
                NSError *jsonErr = nil;
                NSDictionary *wrapper = @{
                    @"projectPath": [NSString stringWithUTF8String:svpPath],
                    @"projectContent": svpString,
                };
                newJuceState = [NSJSONSerialization dataWithJSONObject:wrapper options:0 error:&jsonErr];
                printf("Created new jucePluginState JSON (%lu bytes).\n", (unsigned long)newJuceState.length);
            }

            newInfo[@"jucePluginState"] = newJuceState;
            CFPropertyListRef setRef = (__bridge CFPropertyListRef)newInfo;
            status = AudioUnitSetProperty(au, kAudioUnitProperty_ClassInfo,
                                          kAudioUnitScope_Global, 0,
                                          &setRef, sizeof(setRef));
            printf("SetProperty(ClassInfo) with SVP: status=%d\n", (int)status);
        }

        // Allocate stereo non-interleaved AudioBufferList
        Float32 *bufL = (Float32 *)calloc(maxFrames, sizeof(Float32));
        Float32 *bufR = (Float32 *)calloc(maxFrames, sizeof(Float32));
        size_t ablSize = offsetof(AudioBufferList, mBuffers[0]) + 2 * sizeof(AudioBuffer);
        AudioBufferList *abl = (AudioBufferList *)calloc(1, ablSize);

        // Warmup: pump CFRunLoop + idle render blocks so LiveRender finishes
        printf("Warming up for %.2f s (pumping CFRunLoop + idle renders)...\n", warmupSec);
        int warmupSteps = (int)(warmupSec / 0.02);
        AudioTimeStamp ts = {0};
        ts.mFlags = kAudioTimeStampSampleTimeValid;
        ts.mSampleTime = 0.0;

        for (int w = 0; w < warmupSteps; w++) {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.02, false);
            AudioUnitRenderActionFlags flags = 0;
            abl->mNumberBuffers = 2;
            abl->mBuffers[0].mNumberChannels = 1;
            abl->mBuffers[0].mDataByteSize = maxFrames * sizeof(Float32);
            abl->mBuffers[0].mData = bufL;
            abl->mBuffers[1].mNumberChannels = 1;
            abl->mBuffers[1].mDataByteSize = maxFrames * sizeof(Float32);
            abl->mBuffers[1].mData = bufR;
            memset(bufL, 0, maxFrames * sizeof(Float32));
            memset(bufR, 0, maxFrames * sizeof(Float32));
            AudioUnitRender(au, &flags, &ts, 0, maxFrames, abl);
        }

        // Render with advancing transport
        uint32_t totalFrames = (uint32_t)(durationSec * sampleRate);
        float *outMono = (float *)calloc(totalFrames, sizeof(float));
        hostState.isPlaying = true;
        hostState.currentSample = 0.0;

        double maxPeak = 0.0;
        double sumSq = 0.0;
        int64_t firstNonZero = -1;
        uint32_t framesRendered = 0;
        int blockIdx = 0;

        printf("Rendering %.2f s (%u frames) at %.1f BPM...\n", durationSec, totalFrames, bpm);
        CFAbsoluteTime renderStartWall = CFAbsoluteTimeGetCurrent();

        while (framesRendered < totalFrames) {
            UInt32 n = MIN(maxFrames, totalFrames - framesRendered);
            hostState.stateChanged = (blockIdx == 0) ? true : false;
            hostState.currentSample = (double)framesRendered;

            ts.mFlags = kAudioTimeStampSampleTimeValid;
            ts.mSampleTime = (Float64)framesRendered;

            AudioUnitRenderActionFlags flags = 0;
            abl->mNumberBuffers = 2;
            abl->mBuffers[0].mNumberChannels = 1;
            abl->mBuffers[0].mDataByteSize = n * sizeof(Float32);
            abl->mBuffers[0].mData = bufL;
            abl->mBuffers[1].mNumberChannels = 1;
            abl->mBuffers[1].mDataByteSize = n * sizeof(Float32);
            abl->mBuffers[1].mData = bufR;
            memset(bufL, 0, n * sizeof(Float32));
            memset(bufR, 0, n * sizeof(Float32));

            status = AudioUnitRender(au, &flags, &ts, 0, n, abl);
            if (status != noErr) {
                fprintf(stderr, "ERROR: AudioUnitRender failed at block %d: %d\n", blockIdx, (int)status);
                break;
            }

            for (UInt32 i = 0; i < n; i++) {
                float m = 0.5f * (bufL[i] + bufR[i]);
                outMono[framesRendered + i] = m;
                double a = fabs((double)m);
                if (a > maxPeak) maxPeak = a;
                if (firstNonZero < 0 && a > 1e-6) {
                    firstNonZero = (int64_t)(framesRendered + i);
                }
                sumSq += (double)m * (double)m;
            }

            framesRendered += n;
            blockIdx++;

            if (realtimeSleep) {
                double targetWall = (double)framesRendered / sampleRate;
                double elapsedWall = CFAbsoluteTimeGetCurrent() - renderStartWall;
                double rem = targetWall - elapsedWall;
                if (rem > 0.0005) {
                    CFRunLoopRunInMode(kCFRunLoopDefaultMode, rem, false);
                }
            } else if ((blockIdx % 16) == 0) {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, false);
            }
        }

        double rms = (framesRendered > 0) ? sqrt(sumSq / (double)framesRendered) : 0.0;
        double rmsDb = (rms > 1e-12) ? 20.0 * log10(rms) : -120.0;

        printf("=== Render Results ===\n");
        printf("  framesRendered: %u\n", framesRendered);
        printf("  maxPeak: %.6f\n", maxPeak);
        printf("  rms: %.6f (%.2f dBFS)\n", rms, rmsDb);
        if (firstNonZero >= 0) {
            printf("  firstNonZero: sample %lld (%.4f s)\n", firstNonZero, (double)firstNonZero / sampleRate);
        } else {
            printf("  firstNonZero: NONE\n");
        }
        printf("  HostCallback calls: beatAndTempo=%llu, musicalTime=%llu, transport=%llu, transport2=%llu\n",
               hostState.beatCalls, hostState.musicalCalls, hostState.transportCalls, hostState.transport2Calls);

        if (outWavPath && maxPeak > 0.0) {
            write_wav_float32_mono(outWavPath, outMono, framesRendered, (uint32_t)sampleRate);
            printf("  Wrote WAV: %s\n", outWavPath);
        } else if (outWavPath) {
            printf("  Skipped writing WAV (maxPeak == 0).\n");
        }

        free(outMono);
        free(abl);
        free(bufL);
        free(bufR);
        AudioUnitUninitialize(au);
        AudioComponentInstanceDispose(au);
    }
    return 0;
}
