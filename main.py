import argparse
import hw2

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('-width', type=int, default=640)
    parser.add_argument('-height', type=int, default=480)
    parser.add_argument("-output", type=str)
    subparsers = parser.add_subparsers(dest="hw", required=True)

    # HW 2.1
    p = subparsers.add_parser("2_1")
    p.add_argument('-p0', type=float, nargs=3, default=[0, 0, -1])
    p.add_argument('-p1', type=float, nargs=3, default=[1, 0, -1])
    p.add_argument('-p2', type=float, nargs=3, default=[0, 1, -1])
    p.add_argument('-s', type=float, default=1)
    p.add_argument('-color', type=float, nargs=3, default=[1.0, 0.5, 0.5])
    p.set_defaults(func=hw2.hw2_1)
    # HW 2.2
    p = subparsers.add_parser("2_2")
    p.add_argument('mesh')
    p.add_argument('-s', type=float, default=1)
    p.set_defaults(func=hw2.hw2_2)
    # HW 2.3
    p = subparsers.add_parser("2_3")
    p.add_argument('scene')
    p.set_defaults(func=hw2.hw2_3)
    # HW 2.4
    p = subparsers.add_parser("2_4")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_4)
    # HW 2.5
    p = subparsers.add_parser("2_5")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_5)
    # HW 2.6
    p = subparsers.add_parser("2_6")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_6)
    # HW 2.7
    p = subparsers.add_parser("2_7")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_7)

    args = parser.parse_args()
    args.func(args)