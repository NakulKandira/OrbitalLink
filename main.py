"""ORBITALINK command-line entry point."""
import argparse
from generate_data import generate_dataset
from train import train


def main():
    parser = argparse.ArgumentParser(description="ORBITALINK: ML for space telemetry communication health")
    parser.add_argument("command", choices=["generate", "train", "all"], help="Pipeline stage to run")
    args = parser.parse_args()
    if args.command in ("generate", "all"):
        generate_dataset()
    if args.command in ("train", "all"):
        train()
    if args.command == "all":
        print("\nPipeline complete. Run `python predict.py --demo-row` for a sample inference.")


if __name__ == "__main__":
    main()
