import os


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()

    from .app import create_app

    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
