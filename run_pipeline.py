from src.pipeline.run import run
import argparse
p=argparse.ArgumentParser();p.add_argument("--quick",action="store_true");a=p.parse_args();run(a.quick)
