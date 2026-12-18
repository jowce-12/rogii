"""Stand-in for a one-shot command-line LLM tool: reads a prompt on stdin, prints a reply."""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--upper', default='false', choices=['true', 'false'])
    args = parser.parse_args()
    prompt = sys.stdin.read().strip()
    reply = f'echo-cli heard {len(prompt.split())} words: {prompt}'
    print(reply.upper() if args.upper == 'true' else reply)


if __name__ == '__main__':
    main()
