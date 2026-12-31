# Tests

A test that passes for wrong code is worse than no test. Before you finish one, name a plausible bug it must catch, such as a reversed bit order, an off-by-one in the number of correctable errors, or the right length with wrong symbols. If the test would still pass with that bug, make it stronger.

- **Arrange, act, assert.** Each test checks one behaviour, in blocks with the comments `Arrange`, `Act` and `Assert`. Leave out an empty block, and write `Act and assert` where one line does both, as in an expected exception or a table of one-line checks. In a loop over cases, the blocks go inside the loop. `Arrange` may assert a precondition.
- **Assert the content, not only its form.** Compare the whole array, matrix or polynomial with the expected one. A length, shape, dtype, `> 0` or `is not None` can go next to that comparison, but does not replace it.

  ```python
  assert result.message.shape == (3, 7)  # loose: passes with wrong bits
  np.testing.assert_array_equal(result.message, messages)  # strict
  ```

- **Assert every field the behaviour covers.** For a decoder: `success`, `corrected`, `codeword` and `message`. When decoding fails, also check that the received word comes back unchanged.
- **Take the expected value from an independent source:** a published table, the `galois` package, a closed form, a derivation in a comment, or the message that was encoded. Never copy it from the output of the code under test.
- **Choose inputs that tell bugs apart.** The all-zero word is in every linear code, and all-ones or symmetric words hide a wrong order. Use distinct, asymmetric values, and errors in both the message and the parity.
- **Compare exactly.** Only floats get a tolerance. In a simulation, derive it from the number of errors or samples, and fix the seed.
- **For errors, check the exception type,** and in Python also the message with `match=`.
- **Make sure the assertions run.** If a loop or a branch can skip them, count the checked cases and assert the count.
- **See a new test fail** on its assertion before you trust it: break the code it covers, run it, and restore the code.
- **When a test fails, find out which side is wrong.** Do not loosen an assertion or change an expected value to match the output.
