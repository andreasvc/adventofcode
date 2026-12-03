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
	things = [int(a) for a, _ in Counter(s.splitlines()).most_common()]
	return math.prod(things[:3]), math.prod(things[-3:])


def day2(s):
	waypoints = 'roygbv'
	pos = dist = 0
	for wp in s.strip():
		if wp in waypoints[pos + 1:]:
			dist += waypoints.index(wp) - pos
		else:
			dist += waypoints.index(wp) + len(waypoints) - pos
		pos = dist % len(waypoints)

	maxdist = pos = 0
	agenda = list(s.strip())
	while agenda:
		options = []
		for n, wp in enumerate(agenda):
			if wp in waypoints[pos + 1:]:
				options.append((waypoints.index(wp) - pos, n))
			else:
				options.append((
						waypoints.index(wp) + len(waypoints) - pos, n))
		curdist, n = max(options)
		maxdist += curdist
		pos = waypoints.index(agenda.pop(n))
	return dist, maxdist


def day3(s):
	for inp in s.split('\n\n'):
		lines = inp.splitlines()
		xmax = len(lines[0])
		grid = {(x, y) for y, row in enumerate(lines)
				for x, c in enumerate(row) if c == '#'}
		result1 = result2 = 0
		for x, y in grid:
			for sq in range(1, xmax):
				result1 += ((x + sq, y) in grid
						and (x, y + sq) in grid
						and (x + sq, y + sq) in grid)
				for rot in range(sq):
					result2 += ((x + sq - rot, y + rot) in grid
							and (x + sq - rot - rot, y + sq) in grid
							and (x - rot, y + sq - rot) in grid)
	return result1, result2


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
