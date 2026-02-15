# cython: language_level=3, boundscheck=False

from array import array
from cpython.array cimport array
from cpython.array cimport copy as arraycopy


def parseprog(str s):
	return array('q', [int(a) for a in s.split(',')])


def interpreter(array nums, list inp, bint incremental=False,
		long long pc=0, long long rb=0, bint copy=False):
	"""day 9 version. returns for every output if incremental==True."""
	cdef long long op, a, b
	cdef list outputs = []
	cdef char[:] mode = array('b', [0, 0, 0, 0])
	if pc < 0 or pc > len(nums):
		raise ValueError
	if copy:
		nums = arraycopy(nums)
	while True:
		op = nums.data.as_longlongs[pc]
		mode[1] = op // 100 % 10
		mode[2] = op // 1000 % 10
		mode[3] = op // 10000 % 10
		op = op % 100
		if op == 99:  # halt
			break
		elif op == 3:  # input
			write(nums, 1, inp.pop(0), mode, pc, rb)
			pc += 2
		elif op == 4:  # output
			a = read(nums, 1, mode, pc, rb)
			outputs.append(a)
			pc += 2
			if incremental:
				return outputs, pc, rb
		elif op in [1, 2, 5, 6, 7, 8]:  # add/mult
			a, b = read(nums, 1, mode, pc, rb), read(nums, 2, mode, pc, rb)
			if op == 1:  # add
				write(nums, 3, a + b, mode, pc, rb)
			elif op == 2:  # mult
				write(nums, 3, a * b, mode, pc, rb)
			elif op == 7:  # less than
				write(nums, 3, int(a < b), mode, pc, rb)
			elif op == 8:  # equals
				write(nums, 3, int(a == b), mode, pc, rb)
			# jump if true, jump if zero
			if (op == 5 and a != 0) or (op == 6 and a == 0):
				pc = b
			else:
				pc += 3 if 5 <= op <= 6 else 4
		elif op == 9:  # adjust rb
			rb += read(nums, 1, mode, pc, rb)
			pc += 2
		else:
			raise ValueError(op)
	return outputs, -1, rb  # -1=halt


cdef inline long long read(array nums, long long par, char[:] mode,
		long long pc, long long rb):
	cdef long long idx
	if mode[par] == 0:  # position
		idx = nums.data.as_longlongs[pc + par]
	elif mode[par] == 1:  # immediate
		idx = pc + par
	elif mode[par] == 2:  # relative base
		idx = nums.data.as_longlongs[pc + par] + rb
	else:
		raise ValueError
	if idx < 0:
		raise ValueError
	elif idx >= len(nums):
		nums.extend([0] * (idx - len(nums) + 1))
	return nums.data.as_longlongs[idx]


cdef inline void write(
		array nums, long long par, long long val,
		char[:] mode, long long pc, long long rb):
	cdef long long idx
	if mode[par] == 0:  # position
		idx = nums.data.as_longlongs[pc + par]
	elif mode[par] == 2:  # relative base
		idx = nums.data.as_longlongs[pc + par] + rb
	else:
		raise ValueError
	if idx < 0:
		raise ValueError
	elif idx >= len(nums):
		nums.extend([0] * (idx - len(nums) + 1))
	nums.data.as_longlongs[idx] = val


