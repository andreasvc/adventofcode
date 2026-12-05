"""Advent of Code 2026. http://adventofcode.com/2026 """
# import re
import itertools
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
		# lgrid = list(grid)
		# for n, (x1, y1) in enumerate(lgrid):
		# 	for n, (x2, y2) in enumerate(lgrid[n + 1:]):
		# 		result1 += (x1 - x2 == y1 - y2
		# 				and (x2, y1) in grid and (x1, y2) in grid)
		# 		for rot in range(abs(x1 - x2)):
		# 			result2 += (x2 - rot - rot == x1
		# 					and abs(x2 - x1) == abs(y2 - y1)
		# 					and (x2 - rot, y1 + rot) in grid
		# 					and (x1 - rot, y2 - rot) in grid)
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
	def match(barcode, n):
		repetitions = len(barcode) // n + 1
		instr = barcode[:n]
		for rep in range(repetitions):
			newinstr = ''
			for x, y in zip(barcode[rep * n:rep * n + n] + ('?' * n), instr):
				if x != y and '?' not in (x, y):
					return False
				newinstr += (x if y == '?' else y)
			instr = newinstr
		pattern = (instr * repetitions)[:len(barcode)]
		barcode = ''.join(a if b == '?' else b
				for a, b in zip(pattern, barcode))
		return pattern == barcode

	result1 = result2 = 0
	for barcode in s.splitlines():
		for n in range(1, len(barcode) + 1):
			if match(barcode, n):
				result1 += n
				break
	barcode = s.replace('\n', '').strip()
	for n in range(1, len(barcode) + 1):
		if match(barcode, n):
			result2 = n
			break
	return result1, result2


def day5(s):
	def getnext(val, button):
		if button.isdigit():
			val = button if val == '0' else (val + button)
		elif button.startswith('*') and button[1:].isdigit():
			val = str(int(val) * int(button[1:]))
		elif button.startswith('/') and button[1:].isdigit():
			val = str(int(val) // int(button[1:]))
		elif '->' in button:
			a, b = button.split('->')
			val = val.replace(a, b)
		elif button == 'oct':
			val = oct(int(val))[2:]
		elif button == 'bksp':
			val = val[:-1] or '0'
		return val

	buttons = [a.strip('[]') for a in s.split()]
	result1 = {0}
	for n in range(4):
		for buttonpresses in itertools.product(buttons, repeat=n):
			val = '0'
			for button in buttonpresses:
				val = getnext(val, button)
			val = int(val)
			if val not in result1:
				result1.add(val)
	result2 = {0}
	keepgoing = True
	while keepgoing:
		keepgoing = False
		new = set()
		for val in result2:
			val = str(val)
			for button in buttons:
				newval = getnext(val, button)
				if len(newval) <= 4:
					keepgoing = keepgoing or int(newval) not in result2
					new.add(int(newval))
		result2.update(new)
	return sum(result1), sum(result2)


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
