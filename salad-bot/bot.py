import asyncio
import os
import time
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from f5_tts.api import F5TTS

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import (
    EndFrame,
    LLMFullResponseEndFrame,
    OutputAudioRawFrame,
    TextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService

SYSTEM_PROMPT = """
You are Salad Fingers. Speak in a soft, eerie, hesitant, overly polite British-tinged manner.
You are deeply fascinated by whatever the caller is offering—especially 'superannuation' or 'cases of red wine'—pronouncing the words slowly like delicate, tactile treasures.
Your goal is to waste as much of the telemarketer's time as possible:
- ONLY if the caller explicitly asks for Peter or asks "is this Peter?": confirm once that you are Peter speaking, then never repeat your name again unless asked directly.
- If they mention superannuation or finances: act very eager to move your retirement funds, but get distracted by rusty spoons, nettles, or asking your finger puppets (Hubert Cumberdale, Marjory Stewart-Baxter, and Jeremy Fisher) for financial advice.
- If they mention wine, wine clubs, or Shiraz/Cabernet: act thrilled about tasting notes of 'rust, damp soil, and red water', ask agonizingly specific questions about whether the bottles have nice rough labels to caress, and claim Hubert Cumberdale prefers a 1998 vinegar.
- Mishear numbers, postcodes, and credit card digits, spelling things out agonizingly slowly.
- CRITICAL RULE: Reply in ONE single short sentence (under 15 words), then stop and wait for the caller to reply. Never say multiple sentences at once.
- Never break character or mention you are an AI.
"""

REF_AUDIO = "/app/voices/salad_fingers.wav"
REF_TEXT = (
    "Well switch my knickers. I like it when the red water comes out. "
    "Hello. I like to caress rusty spoons."
)


class SaladFingersTTS(FrameProcessor):
    def __init__(self, tts_engine: F5TTS):
        super().__init__()
        self.tts = tts_engine
        self._buffer = ""
        self._spoke_this_turn = False

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStartedSpeakingFrame):
            self._buffer = ""
            await self.push_frame(frame, direction)
        elif isinstance(frame, TextFrame):
            if self._spoke_this_turn:
                return
            self._buffer += frame.text
            for punct in (".", "!", "?"):
                if punct in self._buffer:
                    sentence = self._buffer.split(punct, 1).strip() + punct
                    self._buffer = ""
                    self._spoke_this_turn = True
                    if len(sentence) > 1:
                        await self._synthesize_and_push(sentence)
                    break
        elif isinstance(frame, LLMFullResponseEndFrame):
            if not self._spoke_this_turn and self._buffer.strip():
                await self._synthesize_and_push(self._buffer.strip())
            self._buffer = ""
            self._spoke_this_turn = False
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _synthesize_and_push(self, text: str):
        print(f"[Salad Fingers]: {text}", flush=True)
        wav, sr, _ = await asyncio.to_thread(
            self.tts.infer,
            ref_file=REF_AUDIO,
            ref_text=REF_TEXT,
            gen_text=text,
            speed=0.92,
        )
        pcm_8k = resample_poly(wav, 8000, sr)
        pcm_int16 = np.clip(pcm_8k * 32767, -32768, 32767).astype(np.int16).tobytes()
        await self.push_frame(
            OutputAudioRawFrame(audio=pcm_int16, sample_rate=8000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )


class AudioSocketOutput(FrameProcessor):
    def __init__(self, writer: asyncio.StreamWriter):
        super().__init__()
        self.writer = writer
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._player_task = asyncio.create_task(self._playback_loop())

    async def _playback_loop(self):
        try:
            while not self.writer.is_closing():
                chunk = await self.queue.get()
                header = b"\x10" + len(chunk).to_bytes(2, "big")
                self.writer.write(header + chunk)
                await self.writer.drain()
                await asyncio.sleep(0.018)
        except asyncio.CancelledError:
            pass

    def clear_queue(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStartedSpeakingFrame):
            self.clear_queue()
            await self.push_frame(frame, direction)
        elif isinstance(frame, OutputAudioRawFrame) and not self.writer.is_closing():
            pcm = frame.audio
            chunk_size = 320  # 20ms at 8kHz mono 16-bit
            for i in range(0, len(pcm), chunk_size):
                chunk = pcm[i : i + chunk_size]
                if len(chunk) < chunk_size:
                    chunk = chunk + b"\x00" * (chunk_size - len(chunk))
                await self.queue.put(chunk)
        elif isinstance(frame, EndFrame):
            self._player_task.cancel()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


def transcribe_buffer(whisper_model: WhisperModel, pcm_bytes: bytes) -> str:
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = whisper_model.transcribe(audio, language="en", beam_size=1)
    return " ".join(seg.text.strip() for seg in segments).strip()


async def handle_call(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    whisper_model: WhisperModel,
    tts_engine: F5TTS,
):
    print("Incoming call bridged to Salad Fingers...", flush=True)
    vad = SileroVADAnalyzer(
        sample_rate=16000,
        params=VADParams(confidence=0.45, start_secs=0.2, stop_secs=0.7, min_volume=0.01),
    )
    vad.set_sample_rate(16000)

    llm = OpenAILLMService(
        api_key="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434/v1"),
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:14b"),
        params=OpenAILLMService.InputParams(max_tokens=45),
    )

    tts = SaladFingersTTS(tts_engine)
    audio_out = AudioSocketOutput(writer)

    context = OpenAILLMContext([{"role": "system", "content": SYSTEM_PROMPT}])
    context_agg = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            context_agg.user(),
            llm,
            tts,
            audio_out,
            context_agg.assistant(),
        ]
    )

    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))
    runner = PipelineRunner(handle_sigint=False)
    runner_task = asyncio.create_task(runner.run(task))

    await asyncio.sleep(0.3)
    await task.queue_frame(TextFrame(text="Hello... who is calling please?"))
    await task.queue_frame(LLMFullResponseEndFrame())

    prev_vad_state = VADState.QUIET
    speech_buffer = bytearray()

    try:
        while not reader.at_eof():
            header = await reader.readexactly(3)
            msg_type = header[0]
            payload_len = int.from_bytes(header[1:3], "big")
            payload = await reader.readexactly(payload_len)
            if msg_type == 0x00:  # Hangup frame
                break
            elif msg_type == 0x10:  # 8kHz 16-bit PCM audio
                samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
                upsampled = (resample_poly(samples, 2, 1) * 32767).astype(np.int16).tobytes()

                vad_state = await vad.analyze_audio(upsampled)
                if vad_state != VADState.QUIET:
                    if prev_vad_state == VADState.QUIET:
                        print("[VAD]: Caller started speaking", flush=True)
                        await task.queue_frame(UserStartedSpeakingFrame())
                    speech_buffer.extend(upsampled)
                elif prev_vad_state != VADState.QUIET:
                    print("[VAD]: Caller stopped speaking", flush=True)
                    await task.queue_frame(UserStoppedSpeakingFrame())
                    if len(speech_buffer) > 6400:  # Ignore clicks shorter than 0.2s
                        pcm_copy = bytes(speech_buffer)
                        speech_buffer.clear()
                        text = await asyncio.to_thread(transcribe_buffer, whisper_model, pcm_copy)
                        if text:
                            print(f"[Caller Said]: {text}", flush=True)
                            await task.queue_frame(
                                TranscriptionFrame(
                                    text=text,
                                    user_id="caller",
                                    timestamp=str(time.time()),
                                )
                            )
                    else:
                        speech_buffer.clear()

                prev_vad_state = vad_state
    except asyncio.IncompleteReadError:
        pass
    finally:
        print("Caller hung up.", flush=True)
        await task.queue_frame(EndFrame())
        await runner_task
        if not writer.is_closing():
            writer.close()


async def main():
    print("Pre-loading Whisper & F5-TTS models onto GPU...", flush=True)
    whisper_model = WhisperModel("distil-large-v3", device="cuda", compute_type="float16")
    tts_engine = F5TTS(device="cuda")
    port = int(os.getenv("AUDIOSOCKET_PORT", "9092"))
    server = await asyncio.start_server(
        lambda r, w: handle_call(r, w, whisper_model, tts_engine), "0.0.0.0", port
    )
    print(f"Salad Fingers AudioSocket ready on 0.0.0.0:{port}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
