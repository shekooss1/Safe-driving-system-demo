"""Send ONE test email with config/email.toml and print exactly what happens.

Run from the repo root:  python -m scripts.test_email you@gmail.com
"""
import sys

from dms import backend


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m scripts.test_email you@gmail.com")
    to = sys.argv[1].strip()
    print("debug mode:", backend._email_debug(), "(must be False to really send)")
    cfg = backend._smtp_config()
    print("smtp:", None if cfg is None else {**cfg, "password": "*" * len(cfg["password"])})
    problem = backend._email_problem()
    if problem:
        sys.exit(f"PROBLEM: {problem}")
    backend._email_file()  # prints a message if the TOML is invalid
    try:
        backend._deliver_code(to, "123456")
    except RuntimeError as exc:
        sys.exit(f"FAILED: {exc}")
    print(f"Done. Check the inbox AND spam of {to}.")


if __name__ == "__main__":
    main()
