import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from db import setup_constraints
from service import process_input


def main():
    setup_constraints()
    print("Thought Graph — type an idea, press Enter. Ctrl+C to quit.\n")

    while True:
        try:
            text = input("Idea: ").strip()
            if not text:
                continue

            print("Processing...\n")
            results = process_input(text)

            if results:
                print(f"'{text}' connects to:")
                for r in results:
                    print(f"  [{r['strength']:.2f}] {r['text']} ({r['type']})")
            else:
                print("No new connections (node may already be fully connected).")
            print()

        except ValueError as e:
            print(f"Error: {e}\n")
        except KeyboardInterrupt:
            print("\nGoodbye.")
            break
        except Exception as e:
            print(f"Unexpected error: {e}\n")


if __name__ == "__main__":
    main()
