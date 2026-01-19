import logging
import asyncio
import os
from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli
from livekit.plugins import deepgram, openai, silero


load_dotenv()
logging.basicConfig(level=logging.INFO)

server = AgentServer()

IGNORE_WORDS = {"yeah", "ok", "okay", "uh", "hmm", "oh"}
INTERRUPT_WORDS = {"stop", "wait", "listen", "no", "but", "cancel"}

def normalize(t: str) -> str:
    return t.lower().strip()

def only_ignore_words(t: str) -> bool:
    toks = [x for x in t.split() if x.isalpha()]
    return toks and all(x in IGNORE_WORDS for x in toks)

def has_interrupt(t: str) -> bool:
    return any(w in t for w in INTERRUPT_WORDS)


@server.rtc_session()
async def entrypoint(ctx: JobContext):

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=deepgram.STT(),

        
        llm=openai.LLM(
            model="llama-3.1-8b-instant",
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        ),

        
        tts=deepgram.TTS(),
    )

    agent = Agent(
        instructions=(
            "You are a helpful assistant. "
            "Speak slowly and clearly. "
            "If the user says stop or wait, immediately stop speaking."
        ),
        
    )

    speaking = False

    @session.on("agent_speech_started")
    def _():
        nonlocal speaking
        speaking = True
        print("AGENT SPEAKING")

    @session.on("agent_speech_finished")
    def _():
        nonlocal speaking
        speaking = False
        print("AGENT FINISHED")

    @session.on("user_transcript_final")
    def _(text: str):
        asyncio.create_task(handle(text))

    async def handle(text: str):
        nonlocal speaking
        text = normalize(text)
        print("USER:", text)

        if speaking:
            if has_interrupt(text):
                print("HARD INTERRUPT")
                await session.interrupt()
                return

            if only_ignore_words(text):
                print("IGNORED")
                return

            print("SOFT INTERRUPT")
            await session.interrupt()
            return

        await session.send_user_message(text)

    await session.start(agent=agent, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
