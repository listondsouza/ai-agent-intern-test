from app.agent import SupportAgent


def main():
    print("=" * 60)
    print("Aster & Row Support Agent")
    print("=" * 60)
    print("Type 'exit' to quit.")
    print()

    agent = SupportAgent()

    while True:
        try:
            user_message = input("You: ").strip()

            if not user_message:
                continue

            if user_message.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            answer = agent.answer(user_message)

            print()
            print("Agent:", answer)
            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        except Exception as error:
            print()
            print("ERROR:", error)
            print()


if __name__ == "__main__":
    main()