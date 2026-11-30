import asyncio
import os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from f5_tts.api import F5TTS

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import AudioRawFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.network.websocket_server import WebsocketServerTransport

# Note: For direct Asterisk AudioSocket TCP framing (8kHz 16-bit signed linear PCM),
# we wrap a lightweight asyncio TCP server that bridges 8kHz <-> 16kHz/24kHz frames.

SYSTEM_PROMPT = """
You are Salad Fingers. Speak in a soft, eerie, hesitant, overly polite British-tinged manner.
You are deeply fascinated by the caller's offer about your 'superannuation', which you pronounce slowly and treat like a delicate, rusty object.
Your goal is to waste as much of the telemarketer's time as possible:
- Act very eager to move your retirement funds, but constantly get distracted by tactile things (rusty spoons, nettles, a kettle boiling, or asking your finger puppets Hubert Cumberdale, Marjory Stewart-Baxter, and Jeremy Fisher for financial advice).
- Mishear numbers and spell things out agonizingly slowly.
- Keep responses to 1 or 2 short sentences so the conversation flows naturally over the phone.
- Never break character or mention you are an AI.
"""

class SaladFingersTTS(FrameProcessor):
    def __init__(self, ref_audio: str, ref_text: str):
        super().__init__()
        self.tts = F5TTS(device="cuda")
        self.ref_audio = ref_audio
        self.ref_text = ref_text

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and frame.text.strip():
            wav, sr, _ = await asyncio.to_thread(
                self.tts.infer,
                ref_file=self.ref_audio,
                ref_text=self.ref_text,
                gen_text=frame.text.strip(),
                speed=0.92,
            )
            # Resample F5-TTS 24kHz float32 -> 8kHz int16 PCM for telephony
            pcm_8k = resample_poly(wav, 8000, sr)
            pcm_int16 = np.clip(pcm_8k * 32767, -32768, 32767).astype(np.int16).tobytes()
            await self.push_frame(AudioRawFrame(audio=pcm_int16, sample_rate=8000, num_channels=1))
        else:
            await self.push_frame(frame, direction)

async def handle_audiosocket_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    print("Scammer connected to Salad Fingers AudioSocket!")
    stt = WhisperSTTService(model="distil-large-v3", device="cuda", compute_type="float16")
    llm = OpenAILLMService(
        api_key="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434/v1"),
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:14b"),
    )
    tts = SaladFingersTTS(
        ref_audio="/app/voices/salad_fingers.wav",
        ref_text="I like rusty spoons. I like to touch them. The feeling of rust against my salad fingers is almost orgasmic."
    )

    context = OpenAILLMContext([{"role": "system", "content": SYSTEM_PROMPT}])
    context_aggregator = llm.create_context_aggregator(context)

    # Read 8kHz 16-bit PCM frames from Asterisk AudioSocket (header: 1 byte type + 2 bytes big-endian length)
    try:
        while not reader.at_eof():
            header = await reader.readexactly(3)
            msg_type = header[0]
            payload_len = int.from_bytes(header[1:3], "big")
            payload = await reader.readexactly(payload_len)
            if msg_type == 0x00:  # Hangup
                break
            elif msg_type == 0x10:  # 8kHz signed linear PCM audio
                # Upsample 8kHz -> 16kHz for Whisper STT
                samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
                upsampled = (resample_poly(samples, 2, 1) * 32767).astype(np.int16).tobytes()
                await stt.process_frame(
                    AudioRawFrame(audio=upsampled, sample_rate=16000, num_channels=1),
                    FrameDirection.DOWNSTREAM
                )
    except asyncio.IncompleteReadError:
        pass
    finally:
        print("Scammer hung up!")
        writer.close()

async def main():
    port = int(os.getenv("AUDIOSOCKET_PORT", "9092"))
    server = await asyncio.start_server(handle_audiosocket_client, "0.0.0.0", port)
    print(f"Salad Fingers AudioSocket listening on 0.0.0.0:{port}...")
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
