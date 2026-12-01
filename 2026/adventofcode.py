"""Advent of Code 2026. http://adventofcode.com/2026 """
# import itertools
# import re
import math
import sys
from collections import Counter

# from functools import cache
# import numpy
# import scipy

sys.path.append('..')
from common import main


def day1(s):
	things = [int(a) for a in s.splitlines()]
	mostcommon = [a for a, _ in Counter(things).most_common()]
	return math.prod(mostcommon[:3]), math.prod(mostcommon[-3:])


def day2(s):
	...


def day3(s):
	...


def day4(s):
	...


def day5(s):
	...


def day6(s):
	...


def day7(s):
	...


def day8(s):
	...


def day9(s):
	...


def day10(s):
	...


def day11(s):
	...


def day12(s):
	...


if __name__ == '__main__':
	main(globals())
