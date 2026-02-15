import os
import re
import sys
import colorama


# https://github.com/bsoyka/advent-of-code-ocr/blob/main/src/advent_of_code_ocr/characters.py
ALPHABET_6 = {
    ".##.\n#..#\n#..#\n####\n#..#\n#..#": "A",
    "###.\n#..#\n###.\n#..#\n#..#\n###.": "B",
    ".##.\n#..#\n#...\n#...\n#..#\n.##.": "C",
    "####\n#...\n###.\n#...\n#...\n####": "E",
    "####\n#...\n###.\n#...\n#...\n#...": "F",
    ".##.\n#..#\n#...\n#.##\n#..#\n.###": "G",
    "#..#\n#..#\n####\n#..#\n#..#\n#..#": "H",
    ".###\n..#.\n..#.\n..#.\n..#.\n.###": "I",
    "..##\n...#\n...#\n...#\n#..#\n.##.": "J",
    "#..#\n#.#.\n##..\n#.#.\n#.#.\n#..#": "K",
    "#...\n#...\n#...\n#...\n#...\n####": "L",
    ".##.\n#..#\n#..#\n#..#\n#..#\n.##.": "O",
    "###.\n#..#\n#..#\n###.\n#...\n#...": "P",
    "###.\n#..#\n#..#\n###.\n#.#.\n#..#": "R",
    ".###\n#...\n#...\n.##.\n...#\n###.": "S",
    "#..#\n#..#\n#..#\n#..#\n#..#\n.##.": "U",
    "#...\n#...\n.#.#\n..#.\n..#.\n..#.": "Y",
    "####\n...#\n..#.\n.#..\n#...\n####": "Z",
}

# https://github.com/bsoyka/advent-of-code-ocr/issues/1
ALPHABET_10 = {
"""\
..##..
.#..#.
#....#
#....#
#....#
######
#....#
#....#
#....#
#....#""": 'A',
"""\
#####.
#....#
#....#
#....#
#####.
#....#
#....#
#....#
#....#
#####.""": 'B',
"""\
.####.
#....#
#.....
#.....
#.....
#.....
#.....
#.....
#....#
.####.""": 'C',
"""\
#####.
#....#
#....#
#....#
#....#
#....#
#....#
#....#
#....#
#####.""": 'D',
"""\
######
#.....
#.....
#.....
#####.
#.....
#.....
#.....
#.....
######""": 'E',
"""\
######
#.....
#.....
#.....
#####.
#.....
#.....
#.....
#.....
#.....""": 'F',
"""\
.####.
#....#
#.....
#.....
#.....
#..###
#....#
#....#
#...##
.###.#""": 'G',
"""\
#....#
#....#
#....#
#....#
######
#....#
#....#
#....#
#....#
#....#""": 'H',
"""\
...###
....#.
....#.
....#.
....#.
....#.
....#.
#...#.
#...#.
.###..""": 'J',
"""\
#....#
#...#.
#..#..
#.#...
##....
##....
#.#...
#..#..
#...#.
#....#""": 'K',
"""\
#.....
#.....
#.....
#.....
#.....
#.....
#.....
#.....
#.....
######""": 'L',
"""\
#....#
##...#
##...#
#.#..#
#.#..#
#..#.#
#..#.#
#...##
#...##
#....#""": 'N',
"""\
.####.
#....#
#....#
#....#
#....#
#....#
#....#
#....#
#....#
.####.""": 'O',
"""\
#####.
#....#
#....#
#....#
#####.
#.....
#.....
#.....
#.....
#.....""": 'P',
"""\
#####.
#....#
#....#
#....#
#####.
#..#..
#...#.
#...#.
#....#
#....#""": 'R',
"""\
#....#
#....#
.#..#.
.#..#.
..##..
..##..
.#..#.
.#..#.
#....#
#....#""": 'X',
"""\
######
.....#
.....#
....#.
...#..
..#...
.#....
#.....
#.....
######""": 'Z',
}


def ocr(text):
	lines = text.splitlines()
	result = ''
	if len(lines) == 6:
		for n in range(len(lines[0]) // 5):
			letter = '\n'.join(line[n * 5:n * 5 + 4] for line in lines)
			result += ALPHABET_6[letter]
	elif len(lines) == 10:
		for n in range(len(lines[0]) // 8 + 1):
			letter = '\n'.join(lines[y][n * 8:n * 8 + 6] for y in range(10))
			result += ALPHABET_10[letter]
	else:
		raise ValueError
	return result


def colortime(time, fmt='%7.3f'):
	"""Returns colored timing."""
	text = fmt % time
	if time > 1.0:
		return colorama.Fore.RED + text + colorama.Fore.RESET
	elif time > 0.1:
		return colorama.Fore.YELLOW + text + colorama.Fore.RESET
	elif time < 0.01:
		return colorama.Fore.GREEN + text + colorama.Fore.RESET
	return text


def benchmark(glb):
	import timeit
	total = 0.0
	for name in list(glb):
		match = re.match(r'day(\d+)[ab]?', name)
		if match is not None and os.path.exists('i%s' % match.group(1)):
			timer = timeit.Timer(
					'%s(inp)' % name,
					setup='inp = open("i%s").read().rstrip("\\n")'
						% match.group(1),
					# number=1,
					globals=glb)
			number, time = timer.autorange()
			time /= number
			total += time
			print('%s\t%ss' % (name, colortime(time)))
	print('total:  %ss' % colortime(total))


def export(glb):
	import json
	results = []
	year = os.path.basename(os.getcwd())
	for n in range(1, 26):
		if not os.path.exists(f'i{n}'):
			continue
		data = open(f'i{n}').read().rstrip('\n')
		part1 = part2 = None
		if f'day{n}' in glb:
			part1 = glb[f'day{n}'](data)
			if isinstance(part1, tuple) and len(part1) == 2:
				part1, part2 = part1
		else:
			if f'day{n}a' in glb:
				part1 = glb[f'day{n}a'](data)
			if f'day{n}b' in glb:
				part2 = glb[f'day{n}b'](data)
		results.append(
				{'year': year, 'day': n, 'input': data,
					'part1': part1, 'part2': part2})
	print(json.dumps(results, default=str))


def main(glb):
	"""CLI. Pass `globals()` as argument."""
	if len(sys.argv) > 1 and sys.argv[1] == 'benchmark':
		benchmark(glb)
	elif len(sys.argv) > 1 and sys.argv[1] == 'export':
		export(glb)
	elif len(sys.argv) > 1 and sys.argv[1].startswith('day'):
		with open('i' + sys.argv[1][3:].rstrip('ab') if len(sys.argv) == 2
				else sys.argv[2]) as inp:
			out = glb[sys.argv[1]](inp.read().rstrip('\n'))
			if isinstance(out, tuple) and len(out) == 2:
				print(*out, sep='\n')
			else:
				print(out)
	else:
		print('unrecognized command.\n'
				'usage: python3 %s day[1-25][ab] [input]\n'
				'or: python3 %s benchmark' % (sys.argv[0], sys.argv[0]))
