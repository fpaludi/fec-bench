#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <deque>
#include <string>
#include <string_view>

#include "fec_bench/channel.hpp"
#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "fec_bench/simulator.hpp"

namespace py = pybind11;
using namespace py::literals;
using namespace fec_bench;

namespace {

/// Removes the common indentation of a docstring, so that it can follow the code.
/// The text lives as long as the process.
const char* doc(std::string_view text) {
  static std::deque<std::string> kept;
  const std::size_t first = text.find_first_not_of('\n');
  const std::size_t indent = text.find_first_not_of(' ', first) - first;
  std::string& out = kept.emplace_back();
  for (std::size_t start = first; start < text.size();) {
    const std::size_t end = std::min(text.find('\n', start), text.size());
    const std::string_view line = text.substr(start, end - start);
    out += line.substr(std::min(indent, line.size()));
    out += '\n';
    start = end + 1;
  }
  out.erase(out.find_last_not_of(" \n") + 1);
  return out.c_str();
}

// ---------------------------------------------------------------------------
// NumPy conversions
// ---------------------------------------------------------------------------

/// An integer array as symbols, refusing floats and anything outside 16 bits.
/// Whether each symbol is in the field is checked by the core.
struct SymbolArray {
  std::vector<Symbol> data;
  std::vector<py::ssize_t> shape;
};

SymbolArray to_symbols(const py::object& object) {
  const py::array input = py::array::ensure(object);
  if (!input) {
    PyErr_Clear();
    throw py::type_error("expected an array of integers");
  }
  const char kind = input.dtype().kind();
  if (input.size() > 0 && kind != 'i' && kind != 'u' && kind != 'b') {
    throw py::type_error("expected an array of integers");
  }
  const auto wide =
      py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(input);
  if (!wide) {
    throw py::error_already_set();
  }
  SymbolArray out;
  out.shape.assign(wide.shape(), wide.shape() + wide.ndim());
  out.data.resize(static_cast<std::size_t>(wide.size()));
  for (std::size_t index = 0; index < out.data.size(); ++index) {
    const std::int64_t value = wide.data()[index];
    if (value < 0 || value > 0xFFFF) {
      throw py::value_error("symbol out of range: " + std::to_string(value));
    }
    out.data[index] = static_cast<Symbol>(value);
  }
  return out;
}

/// uint8 when the alphabet fits, uint16 otherwise.
py::array from_symbols(std::span<const Symbol> data, const std::vector<py::ssize_t>& shape,
                       int bits) {
  if (bits <= 8) {
    py::array_t<std::uint8_t> out(shape);
    std::copy(data.begin(), data.end(), out.mutable_data());
    return out;
  }
  py::array_t<std::uint16_t> out(shape);
  std::copy(data.begin(), data.end(), out.mutable_data());
  return out;
}

/// Splits (length,) or (frames, length) into a frame count.
std::size_t frame_count(const std::vector<py::ssize_t>& shape, int length) {
  if ((shape.size() != 1 && shape.size() != 2) || shape.back() != length) {
    throw py::value_error("expected shape (" + std::to_string(length) + ",) or (frames, " +
                          std::to_string(length) + ")");
  }
  return shape.size() == 1 ? 1 : static_cast<std::size_t>(shape[0]);
}

/// The symbols of a single received word, of shape (codeword_length,).
std::vector<Symbol> one_word(const BlockCode& code, const py::object& word) {
  SymbolArray input = to_symbols(word);
  if (input.shape.size() != 1 || input.shape[0] != code.codeword_length()) {
    throw py::value_error("expected shape (" + std::to_string(code.codeword_length()) + ",)");
  }
  return std::move(input.data);
}

std::vector<py::ssize_t> with_last(std::vector<py::ssize_t> shape, py::ssize_t last) {
  shape.back() = last;
  return shape;
}

// ---------------------------------------------------------------------------
// Batched encode and decode
// ---------------------------------------------------------------------------

struct PyDecodeResult {
  py::object message, codeword, corrected, success, syndrome;
};

py::array encode(const BlockCode& code, const py::object& messages) {
  const SymbolArray input = to_symbols(messages);
  const std::size_t frames = frame_count(input.shape, code.message_length());
  const auto dimension = static_cast<std::size_t>(code.message_length());
  std::vector<Symbol> out;
  {
    py::gil_scoped_release release;
    out.reserve(frames * static_cast<std::size_t>(code.codeword_length()));
    for (std::size_t frame = 0; frame < frames; ++frame) {
      const auto word = code.encode(std::span(input.data).subspan(frame * dimension, dimension));
      out.insert(out.end(), word.begin(), word.end());
    }
  }
  return from_symbols(out, with_last(input.shape, code.codeword_length()), code.bits_per_symbol());
}

template <typename DecodeFrame>
PyDecodeResult decode_batch(const BlockCode& code, const std::vector<py::ssize_t>& shape,
                            std::size_t frames, DecodeFrame decode_frame) {
  std::vector<DecodeResult> results(frames);
  {
    py::gil_scoped_release release;
    for (std::size_t frame = 0; frame < frames; ++frame) {
      results[frame] = decode_frame(frame);
    }
  }
  std::vector<Symbol> messages;
  std::vector<Symbol> codewords;
  std::vector<Symbol> syndromes;
  for (const DecodeResult& result : results) {
    messages.insert(messages.end(), result.message.begin(), result.message.end());
    codewords.insert(codewords.end(), result.codeword.begin(), result.codeword.end());
    syndromes.insert(syndromes.end(), result.syndrome.begin(), result.syndrome.end());
  }
  PyDecodeResult out;
  out.message =
      from_symbols(messages, with_last(shape, code.message_length()), code.bits_per_symbol());
  out.codeword =
      from_symbols(codewords, with_last(shape, code.codeword_length()), code.bits_per_symbol());
  out.syndrome =
      from_symbols(syndromes, with_last(shape, code.codeword_length() - code.message_length()),
                   code.bits_per_symbol());
  if (shape.size() == 1) {
    out.corrected = py::int_(results[0].corrected);
    out.success = py::bool_(results[0].success);
    return out;
  }
  py::array_t<std::int64_t> corrected(static_cast<py::ssize_t>(frames));
  py::array_t<bool> success(static_cast<py::ssize_t>(frames));
  for (std::size_t frame = 0; frame < frames; ++frame) {
    corrected.mutable_data()[frame] = results[frame].corrected;
    success.mutable_data()[frame] = results[frame].success;
  }
  out.corrected = std::move(corrected);
  out.success = std::move(success);
  return out;
}

PyDecodeResult decode(const BlockCode& code, const py::object& received) {
  const SymbolArray input = to_symbols(received);
  const auto length = static_cast<std::size_t>(code.codeword_length());
  return decode_batch(code, input.shape, frame_count(input.shape, code.codeword_length()),
                      [&](std::size_t frame) {
                        return code.decode(std::span(input.data).subspan(frame * length, length));
                      });
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ComplexArray = py::array_t<Complex, py::array::c_style | py::array::forcecast>;

PyDecodeResult decode_llr(const BlockCode& code, const DoubleArray& llr) {
  const std::vector<py::ssize_t> shape(llr.shape(), llr.shape() + llr.ndim());
  const int length = code.codeword_length() * code.bits_per_symbol();
  const std::size_t frames = frame_count(shape, length);
  const double* data = llr.data();
  const auto width = static_cast<std::size_t>(length);
  return decode_batch(code, shape, frames, [&, data](std::size_t frame) {
    return code.decode_llr(std::span(data + frame * width, width));
  });
}

// ---------------------------------------------------------------------------
// Fields, polynomials and matrices
// ---------------------------------------------------------------------------

Symbol checked(const GaloisField& field, std::int64_t value) {
  if (value < 0 || !field.contains(static_cast<std::uint64_t>(value))) {
    throw py::value_error(std::to_string(value) + " is not an element of " + field.to_string());
  }
  return static_cast<Symbol>(value);
}

/// Element-wise function(field, left, right) on integers or arrays, with broadcasting.
template <typename Function>
py::object elementwise(const GaloisField& field, const py::object& left, const py::object& right,
                       Function function) {
  const auto integers = [](const py::object& object) {
    const py::array array = py::array::ensure(object);
    if (!array || (array.dtype().kind() != 'i' && array.dtype().kind() != 'u')) {
      PyErr_Clear();
      throw py::type_error("expected integers");
    }
    return py::array_t<std::int64_t>::ensure(array);
  };
  return py::vectorize([field, function](std::int64_t first, std::int64_t second) -> std::int64_t {
    return function(field, first, second);
  })(integers(left), integers(right));
}

/// Exponents as int64. Those of 2^63 or more do not fit, so they are reduced first: the powers
/// of a nonzero element repeat every order - 1.
py::object signed_exponents(const GaloisField& field, const py::object& exponent) {
  const py::array array = py::array::ensure(exponent);
  if (!array || array.dtype().kind() != 'u') {
    PyErr_Clear();
    return exponent;
  }
  const std::uint64_t group = field.order() - 1;
  return py::vectorize([group](std::uint64_t value) -> std::int64_t {
    // One more group keeps the exponent positive, as the power of zero needs.
    return static_cast<std::int64_t>(value >> 63 ? value % group + group : value);
  })(py::array_t<std::uint64_t>::ensure(array));
}

GFPoly poly_from_object(const GaloisField& field, const py::object& coeffs) {
  SymbolArray input = to_symbols(coeffs);
  if (input.shape.size() != 1) {
    throw py::value_error("coefficients must be one-dimensional");
  }
  return GFPoly(field, std::move(input.data));
}

GFPoly poly_from_int(const py::int_& mask) {  // any size, not limited to 64 bits
  if (mask < py::int_(0)) {
    throw py::value_error("the bit mask must not be negative");
  }
  const auto digits = py::str("{:b}").format(mask).cast<std::string>();
  std::vector<Symbol> coeffs;
  for (char digit : digits) {
    coeffs.push_back(digit == '1');
  }
  return GFPoly(GaloisField(1), std::move(coeffs));
}

/// A GFPoly, or an integer bit mask for a polynomial over GF(2).
GFPoly poly_or_mask(const py::object& poly) {
  if (py::isinstance<GFPoly>(poly)) {
    return poly.cast<GFPoly>();
  }
  // Also takes the integers of NumPy, which are not Python ints.
  const auto mask = py::reinterpret_steal<py::object>(PyNumber_Index(poly.ptr()));
  if (!mask) {
    PyErr_Clear();
    throw py::type_error("expected a GFPoly or an integer bit mask");
  }
  return poly_from_int(mask.cast<py::int_>());
}

GFMatrix matrix_from_object(const GaloisField& field, const py::object& rows) {
  SymbolArray input = to_symbols(rows);
  if (input.shape.size() != 2) {
    throw py::value_error("expected a two-dimensional array");
  }
  return GFMatrix(field, static_cast<std::size_t>(input.shape[0]),
                  static_cast<std::size_t>(input.shape[1]), std::move(input.data));
}

py::array matrix_to_numpy(const GFMatrix& matrix) {
  return from_symbols(
      matrix.data(),
      {static_cast<py::ssize_t>(matrix.rows()), static_cast<py::ssize_t>(matrix.cols())},
      matrix.field().degree());
}

/// A GFMatrix, or an array of 0s and 1s for a matrix over GF(2).
GFMatrix matrix_or_binary(const py::object& matrix) {
  return py::isinstance<GFMatrix>(matrix) ? matrix.cast<GFMatrix>()
                                          : matrix_from_object(GaloisField(1), matrix);
}

void bind_galois(py::module_& pymodule) {
  py::class_<GaloisField>(pymodule, "GaloisField", doc(R"(
          The finite field GF(2^degree), built from a primitive polynomial.

          Call it to make elements: `field(5)`. The element-wise methods work on integers
          and integer arrays, with NumPy broadcasting.

          Args:
              degree: Bits per element, from 1 to 16.
              primitive_poly: Bit mask of the primitive polynomial, highest term included:
                  x^8 + x^4 + x^3 + x^2 + 1 is 0x11D. Zero selects the default.

          Raises:
              ValueError: If the degree is out of range, or the polynomial is not primitive
                  or has another degree.
      )"))
      .def(py::init<int, std::uint32_t>(), "degree"_a, "primitive_poly"_a = 0)
      .def_property_readonly("degree", &GaloisField::degree, "Bits per element.")
      .def_property_readonly("order", &GaloisField::order, "Number of elements, 2^degree.")
      .def_property_readonly("primitive_poly", &GaloisField::primitive_poly,
                             "Bit mask of the primitive polynomial.")
      .def_property_readonly("alpha", &GaloisField::alpha,
                             "The primitive element, whose powers give every nonzero element.")
      .def(
          "__call__",
          [](const GaloisField& field, std::int64_t value) { return field(checked(field, value)); },
          "value"_a, doc(R"(
          Make an element of this field.

          Args:
              value: Integer representation of the element.

          Returns:
              The element.

          Raises:
              ValueError: If the value is not in the field.
      )"))
      .def(
          "exp",
          [](const GaloisField& field, std::int64_t exponent) {
            return field(field.exp(exponent));
          },
          "exponent"_a, doc(R"(
          Power of the primitive element alpha.

          Args:
              exponent: Exponent of any sign.

          Returns:
              The element alpha**exponent.
      )"))
      .def(
          "add",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return GaloisField::add(checked(field, first), checked(field, second));
                });
          },
          "left"_a, "right"_a, doc(R"(
          Add element-wise. Subtraction is the same operation.

          Args:
              left: First terms, as integers.
              right: Second terms, as integers.

          Returns:
              The sums, as integers.

          Raises:
              TypeError: If an input is not made of integers.
              ValueError: If a value is not in the field.
      )"))
      .def(
          "mul",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.mul(checked(field, first), checked(field, second));
                });
          },
          "left"_a, "right"_a, doc(R"(
          Multiply element-wise.

          Args:
              left: First factors, as integers.
              right: Second factors, as integers.

          Returns:
              The products, as integers.

          Raises:
              TypeError: If an input is not made of integers.
              ValueError: If a value is not in the field.
      )"))
      .def(
          "div",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.div(checked(field, first), checked(field, second));
                });
          },
          "dividend"_a, "divisor"_a, doc(R"(
          Divide element-wise.

          Args:
              dividend: Values to divide, as integers.
              divisor: Values to divide by, as integers.

          Returns:
              The quotients, as integers.

          Raises:
              TypeError: If an input is not made of integers.
              ValueError: If a value is not in the field or a divisor is zero.
      )"))
      .def(
          "pow",
          [](const GaloisField& self, const py::object& left, const py::object& exponent) {
            return elementwise(
                self, left, signed_exponents(self, exponent),
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.pow(checked(field, first), second);
                });
          },
          "base"_a, "exponent"_a, doc(R"(
          Raise to integer powers element-wise.

          Args:
              base: Values to raise, as integers.
              exponent: Exponents of any sign. Zero to the power of zero is one.

          Returns:
              The powers, as integers.

          Raises:
              TypeError: If an input is not made of integers.
              ValueError: If a base is not in the field, or is zero with a negative exponent.
      )"))
      .def(
          "log",
          [](const GaloisField& self, const py::object& left) {
            return elementwise(self, left, py::int_(0),
                               [](const GaloisField& field, std::int64_t first, std::int64_t) {
                                 return field.log(checked(field, first));
                               });
          },
          "value"_a, doc(R"(
          Discrete logarithm to the base alpha, element-wise.

          Args:
              value: Values whose logarithm is wanted, as integers.

          Returns:
              The exponents, from 0 to order - 2.

          Raises:
              TypeError: If the input is not made of integers.
              ValueError: If a value is zero or not in the field.
      )"))
      .def(
          "__eq__", [](const GaloisField& left, const GaloisField& right) { return left == right; },
          py::is_operator())
      .def("__hash__",
           [](const GaloisField& self) {
             return py::hash(py::make_tuple(self.degree(), self.primitive_poly()));
           })
      .def("__repr__", &GaloisField::to_string);

  py::class_<GFElement>(pymodule, "GFElement", doc(R"(
          An element of a GaloisField, with the operators + - * / and **.

          Args:
              field: Field of the element.
              value: Integer representation of the element.

          Raises:
              ValueError: If the value is not in the field.
      )"))
      .def(py::init([](const GaloisField& field, std::int64_t value) {
             return field(checked(field, value));
           }),
           "field"_a, "value"_a)
      .def_property_readonly("field", &GFElement::field, "Field of the element.")
      .def_property_readonly("value", &GFElement::value, "Integer representation of the element.")
      .def("inv", &GFElement::inv, doc(R"(
          Multiplicative inverse.

          Returns:
              The inverse.

          Raises:
              ValueError: If the element is zero.
      )"))
      .def("log", &GFElement::log, doc(R"(
          Discrete logarithm to the base alpha.

          Returns:
              The exponent of alpha that gives this element.

          Raises:
              ValueError: If the element is zero.
      )"))
      .def("multiplicative_order", &GFElement::multiplicative_order, doc(R"(
          Smallest positive power of this element that is 1.

          Returns:
              The multiplicative order.

          Raises:
              ValueError: If the element is zero.
      )"))
      .def("minimal_polynomial", &minimal_polynomial, doc(R"(
          Minimal polynomial over GF(2).

          Returns:
              The GFPoly of lowest degree over GF(2) that has this element as a root.
      )"))
      .def(py::self + py::self)
      .def(py::self - py::self)
      .def(py::self * py::self)
      .def(py::self / py::self)
      .def(-py::self)
      .def("__pow__", &GFElement::pow, "exponent"_a)
      .def(py::self == py::self)
      .def("__hash__",
           [](const GFElement& self) {
             return py::hash(py::make_tuple(self.field().degree(), self.field().primitive_poly(),
                                            self.value()));
           })
      .def("__int__", &GFElement::value)
      .def("__index__", &GFElement::value)
      .def("__bool__", [](const GFElement& self) { return !self.is_zero(); })
      .def("__repr__", &GFElement::to_string);

  py::class_<GFPoly>(pymodule, "GFPoly", doc(R"(
          A polynomial over a GaloisField, with the operators + - * // % and divmod.

          Args:
              field: Field of the coefficients.
              coeffs: Integer coefficients, from the highest degree down.

          Raises:
              TypeError: If the coefficients are not integers.
              ValueError: If they are not one-dimensional or not in the field.
      )"))
      .def(py::init(&poly_from_object), "field"_a, "coeffs"_a)
      .def_static("from_int", &poly_from_int, "mask"_a, doc(R"(
          Make a polynomial over GF(2) from a bit mask.

          Args:
              mask: Integer whose bit i is the coefficient of x^i: 0b1011 is x^3 + x + 1.

          Returns:
              The polynomial.

          Raises:
              ValueError: If the mask is negative.
      )"))
      .def_static(
          "from_roots",
          [](const GaloisField& field, const py::object& root_list) {
            const auto roots = to_symbols(root_list).data;
            for (Symbol root : roots) {
              checked(field, root);
            }
            return GFPoly::from_roots(field, roots);
          },
          "field"_a, "roots"_a, doc(R"(
          Make the monic polynomial with the given roots.

          Args:
              field: Field of the roots.
              roots: Roots, as integers. A repeated one counts with its multiplicity.

          Returns:
              The product of (x - root) over the roots.

          Raises:
              TypeError: If the roots are not integers.
              ValueError: If a root is not in the field.
      )"))
      .def_property_readonly("field", &GFPoly::field, "Field of the coefficients.")
      .def_property_readonly("degree", &GFPoly::degree, "Degree, or -1 for the zero polynomial.")
      .def_property_readonly(
          "coeffs",
          [](const GFPoly& self) {
            const auto coeffs = self.coeffs();
            return from_symbols(coeffs, {static_cast<py::ssize_t>(coeffs.size())},
                                self.field().degree());
          },
          "Integer coefficients, from the highest degree down.")
      .def(
          "__call__", [](const GFPoly& self, const GFElement& point) { return self(point); },
          "point"_a, doc(R"(
          Evaluate the polynomial.

          Args:
              point: Element of the same field.

          Returns:
              The value at that point, as an element.

          Raises:
              ValueError: If the fields differ.
      )"))
      .def("derivative", &GFPoly::derivative, doc(R"(
          Formal derivative.

          Returns:
              The derivative.
      )"))
      .def("monic", &GFPoly::monic, doc(R"(
          Scale the polynomial so that its leading coefficient is 1.

          Returns:
              The monic polynomial.
      )"))
      .def(
          "gcd", [](const GFPoly& self, const GFPoly& other) { return gcd(self, other); },
          "other"_a, doc(R"(
          Greatest common divisor.

          Args:
              other: Polynomial over the same field.

          Returns:
              The monic greatest common divisor.

          Raises:
              ValueError: If the fields differ.
      )"))
      .def(py::self + py::self)
      .def(py::self - py::self)
      .def(py::self * py::self)
      .def(
          "__floordiv__", [](const GFPoly& self, const GFPoly& other) { return self / other; },
          py::is_operator())
      .def(
          "__mod__", [](const GFPoly& self, const GFPoly& other) { return self % other; },
          py::is_operator())
      .def("__divmod__", &GFPoly::divmod)
      .def(py::self == py::self)
      .def("__str__", &GFPoly::to_string)
      .def("__repr__", [](const GFPoly& self) {
        return "GFPoly(" + self.to_string() + " over GF(2^" +
               std::to_string(self.field().degree()) + "))";
      });

  py::class_<GFMatrix>(pymodule, "GFMatrix", doc(R"(
          A dense matrix over a GaloisField, with the operators + and @.

          NumPy converts it with `np.array(matrix)`.

          Args:
              field: Field of the entries.
              rows: Two-dimensional array of integers.

          Raises:
              TypeError: If the entries are not integers.
              ValueError: If the array is not two-dimensional or an entry is not in the field.
      )"))
      .def(py::init(&matrix_from_object), "field"_a, "rows"_a)
      .def_static("identity", &GFMatrix::identity, "field"_a, "size"_a, doc(R"(
          Make an identity matrix.

          Args:
              field: Field of the entries.
              size: Number of rows and columns.

          Returns:
              The identity matrix.
      )"))
      .def_property_readonly("field", &GFMatrix::field, "Field of the entries.")
      .def_property_readonly(
          "shape", [](const GFMatrix& self) { return py::make_tuple(self.rows(), self.cols()); },
          "Number of rows and columns.")
      .def("transpose", &GFMatrix::transpose, doc(R"(
          Swap rows and columns.

          Returns:
              The transpose.
      )"))
      .def("to_numpy", &matrix_to_numpy, doc(R"(
          Convert to a NumPy array.

          Returns:
              A copy of the entries, as uint8 or uint16.
      )"))
      .def(
          "__array__",
          [](const GFMatrix& self, const py::object& dtype, const py::object&) -> py::object {
            const py::array array = matrix_to_numpy(self);
            return dtype.is_none() ? py::object(array) : array.attr("astype")(dtype);
          },
          "dtype"_a = py::none(), "copy"_a = py::none())
      .def(
          "rref", [](const GFMatrix& self) { return self.rref(); }, doc(R"(
          Reduced row echelon form.

          Returns:
              The reduced matrix, of the same shape.
      )"))
      .def("rank", &GFMatrix::rank, doc(R"(
          Number of linearly independent rows.

          Returns:
              The rank.
      )"))
      .def("inv", &GFMatrix::inverse, doc(R"(
          Inverse matrix.

          Returns:
              The inverse.

          Raises:
              ValueError: If the matrix is not square or is singular.
      )"))
      .def("null_space", &GFMatrix::null_space, doc(R"(
          Vectors that the matrix maps to zero.

          Returns:
              A matrix whose rows are a basis of the vectors x with A x^T = 0.
      )"))
      .def("is_zero", &GFMatrix::is_zero, doc(R"(
          Tell whether every entry is zero.

          Returns:
              True if so.
      )"))
      .def(py::self + py::self)
      .def(
          "__matmul__", [](const GFMatrix& self, const GFMatrix& other) { return self * other; },
          py::is_operator())
      .def(py::self == py::self)
      .def("__repr__", [](const GFMatrix& self) {
        return "GFMatrix(" + std::to_string(self.rows()) + "x" + std::to_string(self.cols()) +
               " over GF(2^" + std::to_string(self.field().degree()) + "))";
      });
}

void bind_codes(py::module_& pymodule) {
  py::class_<PyDecodeResult>(pymodule, "DecodeResult", doc(R"(
          What a decoder returns.

          For a batch, every attribute has one entry per frame.
      )"))
      .def_readonly("message", &PyDecodeResult::message, "Decoded message.")
      .def_readonly("codeword", &PyDecodeResult::codeword,
                    "Corrected codeword, or the received word if decoding failed.")
      .def_readonly("corrected", &PyDecodeResult::corrected,
                    "Number of symbols changed by the decoder.")
      .def_readonly("success", &PyDecodeResult::success,
                    "False if the decoder detected a word it cannot correct.")
      .def_readonly("syndrome", &PyDecodeResult::syndrome, doc(R"(
          Syndrome of `codeword`, with codeword_length - message_length symbols.

          It is all zero when `codeword` is a valid codeword, which may still not be the one
          that was sent. For the syndrome of the received word, use `LinearBlockCode.syndrome`.
      )"))
      .def("__repr__", [](const PyDecodeResult& self) {
        return py::str("DecodeResult(success={}, corrected={}, message={})")
            .format(self.success, self.corrected, self.message);
      });

  py::class_<BlockCode, std::shared_ptr<BlockCode>>(pymodule, "BlockCode", doc(R"(
          Base class of every code.

          Codewords are systematic unless noted: message first, parity last.
      )"))
      .def_property_readonly("codeword_length", &BlockCode::codeword_length,
                             "Symbols per codeword, n.")
      .def_property_readonly("message_length", &BlockCode::message_length,
                             "Symbols per message, k.")
      .def_property_readonly("rate", &BlockCode::rate,
                             "Code rate, message_length / codeword_length.")
      .def_property_readonly("field", &BlockCode::field, "Symbol alphabet: GF(2) for binary codes.")
      .def_property_readonly("bits_per_symbol", &BlockCode::bits_per_symbol,
                             "Bits per code symbol: 1 for binary codes.")
      .def_property_readonly("name", &BlockCode::name, "Short name, such as \"BCH(255,239,t=2)\".")
      .def("encode", &encode, "message"_a, doc(R"(
          Encode one message or a batch.

          Args:
              message: Integer symbols of shape (message_length,) or (frames, message_length).

          Returns:
              The codewords, of shape (codeword_length,) or (frames, codeword_length).

          Raises:
              TypeError: If the symbols are not integers.
              ValueError: If the shape is wrong or a symbol is not in the field.
      )"))
      .def("decode", &decode, "received"_a, doc(R"(
          Decode one received word or a batch from hard decisions.

          Args:
              received: Integer symbols of shape (codeword_length,) or
                  (frames, codeword_length).

          Returns:
              A DecodeResult with the message, codeword, corrected, success and syndrome of
              each frame.

          Raises:
              TypeError: If the symbols are not integers.
              ValueError: If the shape is wrong or a symbol is not in the field.
      )"))
      .def("decode_llr", &decode_llr, "llr"_a, doc(R"(
          Decode one received word or a batch from bit LLRs.

          The present codes use only the signs, so the result is that of hard decisions.

          Args:
              llr: Values of log(P(0) / P(1)), most significant bit of each symbol first. The
                  last axis has codeword_length * bits_per_symbol values.

          Returns:
              The same as `decode`.

          Raises:
              ValueError: If the shape is wrong.
      )"))
      .def("__repr__", &BlockCode::name);

  py::class_<LinearBlockCode, BlockCode, std::shared_ptr<LinearBlockCode>>(
      pymodule, "LinearBlockCode", doc(R"(
          A linear code from its generator matrix, decoded with a syndrome table.

          Args:
              generator_matrix: A GFMatrix, or an array of 0s and 1s for a binary code. It does
                  not need to be systematic.

          Raises:
              ValueError: If its rows are not linearly independent.
      )"))
      .def(py::init([](const py::object& generator) {
             return std::make_shared<LinearBlockCode>(matrix_or_binary(generator));
           }),
           "generator_matrix"_a)
      .def_static(
          "from_parity_check",
          [](const py::object& parity_check) {
            return LinearBlockCode::from_parity_check(matrix_or_binary(parity_check));
          },
          "parity_check_matrix"_a, doc(R"(
          Make a code from its parity-check matrix.

          Args:
              parity_check_matrix: A GFMatrix, or an array of 0s and 1s for a binary code.
                  Dependent rows are dropped.

          Returns:
              The code, systematic whenever its first columns allow it.

          Raises:
              ValueError: If only the zero word satisfies every check.
      )"))
      .def_property_readonly("generator_matrix", &LinearBlockCode::generator_matrix,
                             "GFMatrix of shape (message_length, codeword_length).")
      .def_property_readonly(
          "parity_check_matrix", &LinearBlockCode::parity_check_matrix,
          "GFMatrix of shape (codeword_length - message_length, codeword_length).")
      .def_property_readonly("correctable_errors", &LinearBlockCode::correctable_errors,
                             "Number of symbol errors that are always corrected.")
      .def_property_readonly("is_systematic", &LinearBlockCode::is_systematic,
                             "True if a codeword starts with its message.")
      .def(
          "syndrome",
          [](const LinearBlockCode& self, const py::object& word) {
            const auto syndrome = self.syndrome(one_word(self, word));
            return from_symbols(syndrome, {static_cast<py::ssize_t>(syndrome.size())},
                                self.bits_per_symbol());
          },
          "received"_a, doc(R"(
          Multiply the parity-check matrix by a received word.

          Args:
              received: Integer symbols of shape (codeword_length,).

          Returns:
              The syndrome symbols, all zero for a codeword.

          Raises:
              TypeError: If the symbols are not integers.
              ValueError: If the shape is wrong or a symbol is not in the field.
      )"))
      .def(
          "is_codeword",
          [](const LinearBlockCode& self, const py::object& word) {
            return self.is_codeword(one_word(self, word));
          },
          "word"_a, doc(R"(
          Tell whether a word belongs to the code.

          Args:
              word: Integer symbols of shape (codeword_length,).

          Returns:
              True if its syndrome is zero.

          Raises:
              TypeError: If the symbols are not integers.
              ValueError: If the shape is wrong or a symbol is not in the field.
      )"))
      .def("minimum_distance", &LinearBlockCode::minimum_distance,
           py::call_guard<py::gil_scoped_release>(), doc(R"(
          Minimum distance, by enumerating every codeword.

          Returns:
              The smallest number of symbols in which two codewords differ.

          Raises:
              ValueError: If message_length * bits_per_symbol is above 20.
      )"));

  py::class_<HammingCode, LinearBlockCode, std::shared_ptr<HammingCode>>(pymodule, "HammingCode",
                                                                         doc(R"(
          Hamming code of length 2^parity_bits - 1, which corrects one error.

          Args:
              parity_bits: Number of parity bits, from 2 to 16.
              primitive_poly: Bit mask of the primitive polynomial of that degree. Zero selects
                  the default.

          Raises:
              ValueError: If parity_bits is out of range or the polynomial is not primitive.
      )"))
      .def(py::init<int, std::uint32_t>(), "parity_bits"_a, "primitive_poly"_a = 0)
      .def_property_readonly("parity_bits", &HammingCode::parity_bits, "Number of parity bits.");

  py::class_<CyclicCode, LinearBlockCode, std::shared_ptr<CyclicCode>>(pymodule, "CyclicCode",
                                                                       doc(R"(
          A cyclic code from its generator polynomial, decoded with a syndrome table.

          Args:
              codeword_length: Symbols per codeword.
              generator_poly: A GFPoly, or a bit mask over GF(2). It must divide
                  x^codeword_length - 1.

          Raises:
              TypeError: If the polynomial is neither a GFPoly nor an integer.
              ValueError: If it does not divide it or leaves no message symbols.
      )"))
      .def(py::init([](int codeword_length, const py::object& generator) {
             return std::make_shared<CyclicCode>(codeword_length, poly_or_mask(generator));
           }),
           "codeword_length"_a, "generator_poly"_a)
      .def_property_readonly("generator_poly", &CyclicCode::generator_poly,
                             "Generator polynomial g(x), monic.")
      .def_property_readonly("check_poly", &CyclicCode::check_poly,
                             "Check polynomial h(x) = (x^codeword_length - 1) / g(x).")
      .def_static(
          "generator_matrix_from_poly",
          [](int codeword_length, const py::object& generator, bool systematic) {
            return CyclicCode::generator_matrix_from_poly(codeword_length, poly_or_mask(generator),
                                                          systematic);
          },
          "codeword_length"_a, "generator_poly"_a, "systematic"_a = true, doc(R"(
          Generator matrix of the cyclic code generated by a polynomial.

          Args:
              codeword_length: Symbols per codeword.
              generator_poly: A GFPoly, or a bit mask over GF(2).
              systematic: True for the form [I | P], False for the shifts of the polynomial.

          Returns:
              The generator matrix, as a GFMatrix.

          Raises:
              TypeError: If the polynomial is neither a GFPoly nor an integer.
              ValueError: If the polynomial does not divide x^codeword_length - 1.
      )"))
      .def_static(
          "parity_check_matrix_from_poly",
          [](int codeword_length, const py::object& generator, bool systematic) {
            return CyclicCode::parity_check_matrix_from_poly(codeword_length,
                                                             poly_or_mask(generator), systematic);
          },
          "codeword_length"_a, "generator_poly"_a, "systematic"_a = true, doc(R"(
          Parity-check matrix of the cyclic code generated by a polynomial.

          Args:
              codeword_length: Symbols per codeword.
              generator_poly: A GFPoly, or a bit mask over GF(2).
              systematic: True for the form [P^T | I], False for the shifts of the reciprocal
                  of the check polynomial.

          Returns:
              The parity-check matrix, as a GFMatrix.

          Raises:
              TypeError: If the polynomial is neither a GFPoly nor an integer.
              ValueError: If the polynomial does not divide x^codeword_length - 1.
      )"));

  py::class_<BCHCode, CyclicCode, std::shared_ptr<BCHCode>>(pymodule, "BCHCode", doc(R"(
          A binary BCH code, decoded with Berlekamp-Massey and Chien search.

          Args:
              codeword_length: Bits per codeword, odd and at least 3. The code is primitive if
                  it is a power of two minus one.
              correctable_errors: Number of errors to correct.
              primitive_poly: Bit mask of the primitive polynomial of the locator field. Zero
                  selects the default.
              first_root: Exponent of the first of the consecutive roots of the generator
                  polynomial.

          Raises:
              ValueError: If an argument is out of range or no message bits are left.
      )"))
      .def(py::init<int, int, std::uint32_t, int>(), "codeword_length"_a, "correctable_errors"_a,
           "primitive_poly"_a = 0, "first_root"_a = 1)
      .def_static(
          "from_generator_poly",
          [](int codeword_length, const py::object& generator, std::uint32_t primitive_poly) {
            return BCHCode::from_generator_poly(codeword_length, poly_or_mask(generator),
                                                primitive_poly);
          },
          "codeword_length"_a, "generator_poly"_a, "primitive_poly"_a = 0, doc(R"(
          Make a binary BCH code from its generator polynomial.

          The first root and the designed distance come from its longest run of
          consecutive roots. They depend on the primitive polynomial: with another one than
          the code was designed with, correctable_errors can be lower.

          Args:
              codeword_length: Bits per codeword, odd and at least 3.
              generator_poly: A GFPoly over GF(2), or a bit mask.
              primitive_poly: Bit mask of the primitive polynomial of the locator field. Zero
                  selects the default.

          Returns:
              The code.

          Raises:
              TypeError: If the polynomial is neither a GFPoly nor an integer.
              ValueError: If the polynomial is not over GF(2) or does not generate a cyclic
                  code of that length.
      )"))
      .def_property_readonly("locator_field", &BCHCode::locator_field,
                             "Field that contains the roots of the generator polynomial.")
      .def_property_readonly("designed_distance", &BCHCode::designed_distance,
                             "Designed distance. The minimum distance can be larger.")
      .def_property_readonly("first_root", &BCHCode::first_root,
                             "Exponent of the first of the consecutive roots.");

  py::class_<ReedSolomonCode, BCHCode, std::shared_ptr<ReedSolomonCode>>(pymodule,
                                                                         "ReedSolomonCode", doc(R"(
          A Reed-Solomon code, decoded with Berlekamp-Massey, Chien search and Forney.

          For other lengths, wrap it in ShortenedCode.

          Args:
              codeword_length: Symbols per codeword, a divisor of the order of the field minus
                  one.
              message_length: Symbols per message.
              field: Symbol alphabet. By default, the field with codeword_length + 1 elements.
              first_root: Exponent of the first of the consecutive roots of the generator
                  polynomial.

          Raises:
              ValueError: If a length is out of range or does not fit the field.
      )"))
      .def(py::init([](int codeword_length, int message_length,
                       const std::optional<GaloisField>& field, int first_root) {
             if (field) {
               return std::make_shared<ReedSolomonCode>(codeword_length, message_length, *field,
                                                        first_root);
             }
             return std::make_shared<ReedSolomonCode>(
                 codeword_length, message_length,
                 ReedSolomonCode(codeword_length, message_length).field(), first_root);
           }),
           "codeword_length"_a, "message_length"_a, "field"_a = py::none(), "first_root"_a = 1);

  const auto hold = [](const std::shared_ptr<LinearBlockCode>& base) {
    return std::shared_ptr<const LinearBlockCode>(base);
  };
  py::class_<ShortenedCode, LinearBlockCode, std::shared_ptr<ShortenedCode>>(
      pymodule, "ShortenedCode", doc(R"(
          Drops the first message symbols of a systematic code.

          Args:
              base: Code to shorten.
              shortened_by: Number of message symbols to drop.

          Raises:
              ValueError: If the base code is not systematic or no message symbols are left.
      )"))
      .def(py::init([hold](const std::shared_ptr<LinearBlockCode>& base, int shortened_by) {
             return std::make_shared<ShortenedCode>(hold(base), shortened_by);
           }),
           "base"_a, "shortened_by"_a);
  py::class_<ExtendedCode, LinearBlockCode, std::shared_ptr<ExtendedCode>>(pymodule, "ExtendedCode",
                                                                           doc(R"(
          Adds an overall parity symbol to a systematic code.

          It corrects as many errors as the base code. If that code is binary with odd
          distance, it also detects one more.

          Args:
              base: Code to extend.

          Raises:
              ValueError: If the base code is not systematic.
      )"))
      .def(py::init([hold](const std::shared_ptr<LinearBlockCode>& base) {
             return std::make_shared<ExtendedCode>(hold(base));
           }),
           "base"_a);

  pymodule.def(
      "symbols_to_bits",
      [](const py::object& symbols, int bits) {
        SymbolArray input = to_symbols(symbols);
        if (input.shape.empty()) {
          throw py::value_error("expected an array");
        }
        return from_symbols(symbols_to_bits(input.data, bits),
                            with_last(input.shape, input.shape.back() * bits), 1);
      },
      "symbols"_a, "bits_per_symbol"_a, doc(R"(
          Split symbols into bits, most significant bit first.

          Args:
              symbols: Array of integer symbols.
              bits_per_symbol: Bits in each symbol, from 1 to 16.

          Returns:
              The bits. The last axis is bits_per_symbol times longer.

          Raises:
              TypeError: If the symbols are not integers.
              ValueError: If bits_per_symbol is out of range or a symbol does not fit in it.
      )"));
  pymodule.def(
      "bits_to_symbols",
      [](const py::object& bit_array, int bits) {
        SymbolArray input = to_symbols(bit_array);
        if (input.shape.empty() || bits < 1 || input.shape.back() % bits) {
          throw py::value_error("the last axis must be a multiple of bits_per_symbol");
        }
        return from_symbols(bits_to_symbols(input.data, bits),
                            with_last(input.shape, input.shape.back() / bits), bits);
      },
      "bits"_a, "bits_per_symbol"_a, doc(R"(
          Join bits into symbols, most significant bit first.

          Args:
              bits: Array of 0s and 1s. Its last axis is a multiple of bits_per_symbol.
              bits_per_symbol: Bits in each symbol, from 1 to 16.

          Returns:
              The symbols. The last axis is bits_per_symbol times shorter.

          Raises:
              TypeError: If the bits are not integers.
              ValueError: If the last axis has the wrong length, bits_per_symbol is out of
                  range, or a value is not 0 or 1.
      )"));
}

template <typename T>
py::array to_array(const std::vector<T>& values) {
  return py::array_t<T>(static_cast<py::ssize_t>(values.size()), values.data());
}

std::span<const Complex> flat(const ComplexArray& array) {
  if (array.ndim() != 1) {
    throw py::value_error("expected a one-dimensional array of symbols");
  }
  return {array.data(), static_cast<std::size_t>(array.size())};
}

void bind_link(py::module_& pymodule) {
  py::enum_<LlrMethod>(pymodule, "LlrMethod", "How to compute LLRs.")
      .value("EXACT", LlrMethod::Exact)
      .value("MAX_LOG", LlrMethod::MaxLog);
  py::enum_<Demapper>(pymodule, "Demapper", "What the decoder receives.")
      .value("HARD", Demapper::Hard)
      .value("LLR_EXACT", Demapper::LlrExact)
      .value("LLR_MAX_LOG", Demapper::LlrMaxLog);

  py::class_<Modulation, std::shared_ptr<Modulation>>(
      pymodule, "Modulation",
      "Maps groups of bits to complex symbols with unit average energy, and back.")
      .def_property_readonly("name", &Modulation::name, "Short name, such as \"QPSK\".")
      .def_property_readonly("bits_per_symbol", &Modulation::bits_per_symbol,
                             "Bits per modulation symbol.")
      .def_property_readonly(
          "constellation", [](const Modulation& self) { return to_array(self.constellation()); },
          "Points indexed by label, the first bit being the most significant.")
      .def(
          "modulate",
          [](const Modulation& self, const py::object& bits) {
            const SymbolArray input = to_symbols(bits);
            if (input.shape.size() != 1) {
              throw py::value_error("expected a one-dimensional array of bits");
            }
            return to_array(self.modulate(input.data));
          },
          "bits"_a, doc(R"(
          Map bits to symbols.

          Args:
              bits: One-dimensional array of 0s and 1s, a multiple of bits_per_symbol.

          Returns:
              The complex symbols, with unit average energy.

          Raises:
              TypeError: If the bits are not integers.
              ValueError: If the shape is wrong or a value is not 0 or 1.
      )"))
      .def(
          "demodulate_hard",
          [](const Modulation& self, const ComplexArray& received) {
            const auto bits = self.demodulate_hard(flat(received));
            return from_symbols(bits, {static_cast<py::ssize_t>(bits.size())}, 1);
          },
          "received"_a, doc(R"(
          Decide the bits of the nearest constellation point.

          Args:
              received: One-dimensional array of complex symbols.

          Returns:
              The bits, bits_per_symbol for each symbol.

          Raises:
              ValueError: If the array is not one-dimensional.
      )"))
      .def(
          "demodulate_llr",
          [](const Modulation& self, const ComplexArray& received, double noise_variance,
             LlrMethod method) {
            return to_array(self.demodulate_llr(flat(received), noise_variance, method));
          },
          "received"_a, "noise_variance"_a, "method"_a = LlrMethod::Exact, doc(R"(
          Compute the LLR of each bit, for equally likely bits.

          Args:
              received: One-dimensional array of complex symbols.
              noise_variance: Total noise variance over I and Q.
              method: Exact or max-log.

          Returns:
              The values of log(P(0) / P(1)), so positive means 0.

          Raises:
              ValueError: If the array is not one-dimensional or the variance is not positive.
      )"))
      .def("__repr__", &Modulation::name);
  py::class_<SquareQam, Modulation, std::shared_ptr<SquareQam>>(pymodule, "SquareQam", doc(R"(
          Square QAM made of two independent Gray-mapped axes.

          Args:
              bits_per_axis: Bits carried by each of I and Q, from 1 to 5.

          Raises:
              ValueError: If bits_per_axis is out of range.
      )"))
      .def(py::init<int>(), "bits_per_axis"_a);
  py::class_<Qpsk, SquareQam, std::shared_ptr<Qpsk>>(pymodule, "QPSK",
                                                     "Gray-mapped QPSK, 2 bits per symbol.")
      .def(py::init<>());
  py::class_<Qam16, SquareQam, std::shared_ptr<Qam16>>(pymodule, "QAM16",
                                                       "Gray-mapped 16-QAM, 4 bits per symbol.")
      .def(py::init<>());

  py::class_<AwgnChannel>(pymodule, "AwgnChannel", doc(R"(
          Complex Gaussian channel, for symbols with unit average energy.

          Args:
              es_n0_db: Es/N0 in dB.
              seed: Seed of the noise. The same seed gives the same noise.

          Raises:
              ValueError: If es_n0_db is not finite.
      )"))
      .def(py::init<double, std::uint64_t>(), "es_n0_db"_a, "seed"_a = 0)
      .def_property("es_n0_db", &AwgnChannel::es_n0_db, &AwgnChannel::set_es_n0_db,
                    "Es/N0 in dB. Setting it does not restart the noise.")
      .def_property_readonly("noise_variance", &AwgnChannel::noise_variance,
                             "Total noise variance over I and Q.")
      .def("reseed", &AwgnChannel::reseed, "seed"_a, doc(R"(
          Restart the noise.

          Args:
              seed: New seed.
      )"))
      .def(
          "transmit",
          [](AwgnChannel& self, const ComplexArray& symbols) {
            return to_array(self.transmit(flat(symbols)));
          },
          "symbols"_a, doc(R"(
          Add noise. Consecutive calls draw fresh noise.

          Args:
              symbols: One-dimensional array of complex symbols.

          Returns:
              The received symbols.

          Raises:
              ValueError: If the array is not one-dimensional.
      )"));

  pymodule.def("ebn0_to_esn0_db", &ebn0_to_esn0_db, "eb_n0_db"_a, "rate"_a, "bits_per_symbol"_a,
               doc(R"(
          Convert Eb/N0 to Es/N0, both in dB.

          Eb is the energy per information bit, so the rate loss of the code is included.

          Args:
              eb_n0_db: Eb/N0 in dB.
              rate: Code rate. Use 1 for an uncoded link.
              bits_per_symbol: Bits per modulation symbol.

          Returns:
              Es/N0 in dB.

          Raises:
              ValueError: If rate or bits_per_symbol is out of range.
      )"));
  pymodule.def("esn0_to_ebn0_db", &esn0_to_ebn0_db, "es_n0_db"_a, "rate"_a, "bits_per_symbol"_a,
               doc(R"(
          Convert Es/N0 to Eb/N0, both in dB.

          Args:
              es_n0_db: Es/N0 in dB.
              rate: Code rate. Use 1 for an uncoded link.
              bits_per_symbol: Bits per modulation symbol.

          Returns:
              Eb/N0 in dB.

          Raises:
              ValueError: If rate or bits_per_symbol is out of range.
      )"));

  py::class_<SimulationResult>(pymodule, "SimulationResult", "Error counts of one SNR point.")
      .def_readonly("frames", &SimulationResult::frames, "Codewords sent.")
      .def_readonly("frame_errors", &SimulationResult::frame_errors, "Frames with a wrong message.")
      .def_readonly("undetected_errors", &SimulationResult::undetected_errors,
                    "Wrong frames that the decoder reported as good.")
      .def_readonly("info_bits", &SimulationResult::info_bits, "Message bits sent.")
      .def_readonly("info_bit_errors", &SimulationResult::info_bit_errors,
                    "Wrong message bits after decoding.")
      .def_readonly("info_bit_errors_sq", &SimulationResult::info_bit_errors_sq,
                    "Sum over the frames of their message bit errors squared.")
      .def_readonly("channel_bits", &SimulationResult::channel_bits, "Codeword bits sent.")
      .def_readonly("channel_bit_errors", &SimulationResult::channel_bit_errors,
                    "Wrong codeword bits before decoding.");

  pymodule.def(
      "simulate",
      [](const BlockCode& code, const Modulation& modulation, double es_n0_db,
         std::uint64_t min_frame_errors, std::uint64_t max_info_bits, std::uint64_t seed,
         int threads, Demapper demapper) {
        const SimulationConfig config{es_n0_db, min_frame_errors, max_info_bits,
                                      seed,     threads,          demapper};
        bool interrupted = false;
        SimulationResult result;
        {
          py::gil_scoped_release release;
          result = simulate(code, modulation, config, [&] {  // lets Ctrl-C through
            const py::gil_scoped_acquire acquire;
            return interrupted = PyErr_CheckSignals() != 0;
          });
        }
        if (interrupted) {
          throw py::error_already_set();
        }
        return result;
      },
      "code"_a, "modulation"_a, "es_n0_db"_a, "min_frame_errors"_a = 100,
      "max_info_bits"_a = 100'000'000, "seed"_a = 0, "threads"_a = 0, "demapper"_a = Demapper::Hard,
      doc(R"(
          Send random messages through the whole link at one Es/N0 and count the errors.

          The result depends on the arguments, but not on the number of threads.

          Args:
              code: Code to test.
              modulation: Modulation to use.
              es_n0_db: Es/N0 in dB.
              min_frame_errors: Stop once this many frames are wrong.
              max_info_bits: Stop once this many message bits were sent.
              seed: Seed of the messages and the noise.
              threads: Number of threads. Zero uses every hardware thread.
              demapper: What the decoder receives.

          Returns:
              The SimulationResult with the error counts.

          Raises:
              ValueError: If a limit is zero, or the SNR or the number of threads is not valid.
      )"));
}

}  // namespace

PYBIND11_MODULE(_core, pymodule) {
  pymodule.doc() = "C++ core of fec_bench";
  bind_galois(pymodule);
  bind_codes(pymodule);
  bind_link(pymodule);
}
