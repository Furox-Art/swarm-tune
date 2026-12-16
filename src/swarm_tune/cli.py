import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="swarm-tune",
        description="Distributed multi-node training over SSH tunnels with Top-K compression and Drive merge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    host_p = sub.add_parser("host", help="Start coordinator node.")
    host_p.add_argument("--port", type=int, default=29500)
    host_p.add_argument("--drive-dir", default="/content/drive/MyDrive/swarm-tune")

    join_p = sub.add_parser("join", help="Join a coordinator over SSH tunnel.")
    join_p.add_argument("--tunnel", required=True, help="Tunnel host:port")
    join_p.add_argument("--top-k", type=float, default=0.1)

    args = parser.parse_args()
    if args.command == "host":
        print(f"[swarm-tune] Host listening on port {args.port}, Drive output: {args.drive_dir}")
    elif args.command == "join":
        print(f"[swarm-tune] Joining {args.tunnel} with top-k={args.top_k}")


if __name__ == "__main__":
    main()
