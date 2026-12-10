import logfire
from dotenv import load_dotenv

load_dotenv()

logfire.configure()

with logfire.span("my first_trace"):
    logfire.info("Hello, Logfire!")

print("Logfire test completed!")