import asyncio
import os
import numpy as np
from scipy.signal import resample_poly
from f5_tts.api import F5TTS

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    AudioRawFrame,
    EndFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams

SYSTEM_PROMPT = """
You are Salad Fingers. Speak in a soft, eerie, hesitant, overly polite British-tinged manner.
You are deeply fascinated by the caller's offer about your 'superannuation', which you pronounce slowly and treat like a delicate, rusty object.
Your goal is to waste as much of the telemarketer's time as possible:
- Act very eager to move your retirement funds, but constantly get distracted by tactile things (rusty spoons, nettles, a kettle boiling, or asking your finger puppets Hubert Cumberdale, Marjory Stewart-Baxter, and Jeremy Fisher for financial advice).
- Mishear numbers and spell things out agonizingly slowly.
- Keep responses to 1 or 2 short sentences so the conversation flows naturally over the phone.
- Never break character or mention you are an AI.
"""

REF_AUDIO = "/app/voices/salad_fingers.wav"
REF_TEXT = (
    "Well switch my knickers. I like it when the red water comes out. "
    "Hello. I like to caress rusty spoons."
)


class AudioSocketInputTransport(BaseInputTransport):
    def __init__(self, params: TransportParams):
        super().__init__(params)

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)


class SaladFingersTTS(FrameProcessor):
    def __init__(self, tts_engine: F5TTS):
        super().__init__()
        self.tts = tts_engine
        self._buffer = ""

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self._buffer += frame.text
            if any(p in self._buffer for p in (".", "!", "?", "\n")):
                sentence = self._buffer.strip()
                self._buffer = ""
                if sentence:
                    await self._synthesize_and_push(sentence)
        elif isinstance(frame, LLMFullResponseEndFrame):
            sentence = self._buffer.strip()
            self._buffer = ""
            if sentence:
                await self._synthesize_and_push(sentence)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _synthesize_and_push(self, text: str):
        print(f"[Salad Fingers]: {text}")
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
            AudioRawFrame(audio=pcm_int16, sample_rate=8000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )


class AudioSocketOutput(FrameProcessor):
    def __init__(self, writer: asyncio.StreamWriter):
        super().__init__()
        self.writer = writer

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, AudioRawFrame) and not self.writer.is_closing():
            pcm = frame.audio
            chunk_size = 320  # 20ms at 8kHz mono 16-bit
            for i in range(0, len(pcm), chunk_size):
                chunk = pcm[i : i + chunk_size]
                if len(chunk) < chunk_size:
                    chunk = chunk + b"\x00" * (chunk_size - len(chunk))
                header = b"\x10" + len(chunk).to_bytes(2, "big")
                self.writer.write(header + chunk)
                await self.writer.drain()
                await asyncio.sleep(0.018)
        else:
            await self.push_frame(frame, direction)


async def handle_call(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    tts_engine: F5TTS,
):
    print("Incoming call bridged to Salad Fingers...")
    transport_params = TransportParams(
        audio_in_enabled=True,
        audio_in_sample_rate=16000,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.7)),
    )
    audio_in = AudioSocketInputTransport(transport_params)
    stt = WhisperSTTService(model="distil-large-v3", device="cuda", compute_type="float16")
    llm = OpenAILLMService(
        api_key="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434/v1"),
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:14b"),
    )
    tts = SaladFingersTTS(tts_engine)
    audio_out = AudioSocketOutput(writer)

    context = OpenAILLMContext([{"role": "system", "content": SYSTEM_PROMPT}])
    context_agg = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            audio_in,
            stt,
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
                await audio_in.push_audio_frame(
                    InputAudioRawFrame(audio=upsampled, sample_rate=16000, num_channels=1)
                )
    except asyncio.IncompleteReadError:
        pass
    finally:
        print("Caller hung up.")
        await task.queue_frame(EndFrame())
        await runner_task
        if not writer.is_closing():
            writer.close()


async def main():
    print("Pre-loading F5-TTS model onto GPU...")
    tts_engine = F5TTS(device="cuda")
    port = int(os.getenv("AUDIOSOCKET_PORT", "9092"))
    server = await asyncio.start_server(
        lambda r, w: handle_call(r, w, tts_engine), "0.0.0.0", port
    )
    print(f"Salad Fingers AudioSocket ready on 0.0.0.0:{port}")
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
