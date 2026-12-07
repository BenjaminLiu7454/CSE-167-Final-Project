import argparse
import hw2
import video

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('-width', type=int, default=640)
    parser.add_argument('-height', type=int, default=480)
    parser.add_argument("-output", type=str)
    subparsers = parser.add_subparsers(dest="hw", required=True)
    
    # HW 2.7
    p = subparsers.add_parser("2_7")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_7)
    # TEST RENDER
    p = subparsers.add_parser("proj")
    p.add_argument('scene')                                                     
    p.add_argument('-time', type=float, default=0)                               
    p.set_defaults(func=hw2.proj)
    video.add_arguments(p)                                                      #video args

    args = parser.parse_args()
    args.func(args)