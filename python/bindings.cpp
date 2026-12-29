#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fec_bench/channel.hpp"
#include "fec_bench/hamming_code.hpp"
#include "fec_bench/modified_codes.hpp"
#include "fec_bench/reed_solomon_code.hpp"
#include "fec_bench/simulator.hpp"

namespace py = pybind11;
using namespace py::literals;
using namespace fec_bench;

namespace {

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

std::vector<py::ssize_t> with_last(std::vector<py::ssize_t> shape, py::ssize_t last) {
  shape.back() = last;
  return shape;
}

// ---------------------------------------------------------------------------
// Batched encode and decode
// ---------------------------------------------------------------------------

struct PyDecodeResult {
  py::object message, codeword, corrected, success;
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
  for (const DecodeResult& result : results) {
    messages.insert(messages.end(), result.message.begin(), result.message.end());
    codewords.insert(codewords.end(), result.codeword.begin(), result.codeword.end());
  }
  PyDecodeResult out;
  out.message =
      from_symbols(messages, with_last(shape, code.message_length()), code.bits_per_symbol());
  out.codeword =
      from_symbols(codewords, with_last(shape, code.codeword_length()), code.bits_per_symbol());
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
  return py::isinstance<py::int_>(poly) ? poly_from_int(poly.cast<py::int_>())
                                        : poly.cast<GFPoly>();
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
  py::class_<GaloisField>(
      pymodule, "GaloisField",
      "The field GF(2^m) built from a primitive polynomial given as a bit mask, "
      "e.g. GaloisField(8, 0x11D). Call it to make elements: field(5).")
      .def(py::init<int, std::uint32_t>(), "degree"_a, "primitive_poly"_a = 0)
      .def_property_readonly("degree", &GaloisField::degree)
      .def_property_readonly("order", &GaloisField::order, "Number of elements, 2^m")
      .def_property_readonly("primitive_poly", &GaloisField::primitive_poly)
      .def_property_readonly("alpha", &GaloisField::alpha, "The primitive element")
      .def(
          "__call__",
          [](const GaloisField& field, std::int64_t value) { return field(checked(field, value)); },
          "value"_a)
      .def(
          "exp",
          [](const GaloisField& field, std::int64_t exponent) {
            return field(field.exp(exponent));
          },
          "exponent"_a, "alpha**exponent")
      .def(
          "add",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return GaloisField::add(checked(field, first), checked(field, second));
                });
          },
          "left"_a, "right"_a, "Element-wise sum of integer arrays")
      .def(
          "mul",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.mul(checked(field, first), checked(field, second));
                });
          },
          "left"_a, "right"_a, "Element-wise product of integer arrays")
      .def(
          "div",
          [](const GaloisField& self, const py::object& left, const py::object& right) {
            return elementwise(
                self, left, right,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.div(checked(field, first), checked(field, second));
                });
          },
          "dividend"_a, "divisor"_a, "Element-wise quotient of integer arrays")
      .def(
          "pow",
          [](const GaloisField& self, const py::object& left, const py::object& exponent) {
            return elementwise(
                self, left, exponent,
                [](const GaloisField& field, std::int64_t first, std::int64_t second) {
                  return field.pow(checked(field, first), second);
                });
          },
          "base"_a, "exponent"_a, "Element-wise power, with integer exponents of any sign")
      .def(
          "log",
          [](const GaloisField& self, const py::object& left) {
            return elementwise(self, left, py::int_(0),
                               [](const GaloisField& field, std::int64_t first, std::int64_t) {
                                 return field.log(checked(field, first));
                               });
          },
          "value"_a, "Element-wise discrete logarithm base alpha")
      .def(
          "__eq__", [](const GaloisField& left, const GaloisField& right) { return left == right; },
          py::is_operator())
      .def("__hash__",
           [](const GaloisField& self) {
             return py::hash(py::make_tuple(self.degree(), self.primitive_poly()));
           })
      .def("__repr__", &GaloisField::to_string);

  py::class_<GFElement>(pymodule, "GFElement", "An element of a GaloisField, with + - * / and **.")
      .def(py::init([](const GaloisField& field, std::int64_t value) {
             return field(checked(field, value));
           }),
           "field"_a, "value"_a)
      .def_property_readonly("field", &GFElement::field)
      .def_property_readonly("value", &GFElement::value)
      .def("inv", &GFElement::inv, "Multiplicative inverse")
      .def("log", &GFElement::log, "Discrete logarithm base alpha")
      .def("multiplicative_order", &GFElement::multiplicative_order)
      .def("minimal_polynomial", &minimal_polynomial, "Minimal polynomial over GF(2)")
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

  py::class_<GFPoly>(
      pymodule, "GFPoly",
      "A polynomial over a GaloisField. Coefficients go from the highest degree down.")
      .def(py::init(&poly_from_object), "field"_a, "coeffs"_a)
      .def_static("from_int", &poly_from_int, "mask"_a,
                  "Over GF(2), from a bit mask: 0b1011 is x^3 + x + 1")
      .def_static(
          "from_roots",
          [](const GaloisField& field, const py::object& root_list) {
            const auto roots = to_symbols(root_list).data;
            for (Symbol root : roots) {
              checked(field, root);
            }
            return GFPoly::from_roots(field, roots);
          },
          "field"_a, "roots"_a)
      .def_property_readonly("field", &GFPoly::field)
      .def_property_readonly("degree", &GFPoly::degree, "Degree, or -1 for the zero polynomial")
      .def_property_readonly("coeffs",
                             [](const GFPoly& self) {
                               const auto coeffs = self.coeffs();
                               return from_symbols(coeffs,
                                                   {static_cast<py::ssize_t>(coeffs.size())},
                                                   self.field().degree());
                             })
      .def(
          "__call__", [](const GFPoly& self, const GFElement& point) { return self(point); },
          "point"_a)
      .def("derivative", &GFPoly::derivative)
      .def("monic", &GFPoly::monic)
      .def(
          "gcd", [](const GFPoly& self, const GFPoly& other) { return gcd(self, other); },
          "other"_a)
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

  py::class_<GFMatrix>(pymodule, "GFMatrix", "A dense matrix over a GaloisField.")
      .def(py::init(&matrix_from_object), "field"_a, "rows"_a)
      .def_static("identity", &GFMatrix::identity, "field"_a, "size"_a)
      .def_property_readonly("field", &GFMatrix::field)
      .def_property_readonly(
          "shape", [](const GFMatrix& self) { return py::make_tuple(self.rows(), self.cols()); })
      .def("transpose", &GFMatrix::transpose)
      .def("to_numpy", &matrix_to_numpy)
      .def(
          "__array__",
          [](const GFMatrix& self, const py::object& dtype, const py::object&) -> py::object {
            const py::array array = matrix_to_numpy(self);
            return dtype.is_none() ? py::object(array) : array.attr("astype")(dtype);
          },
          "dtype"_a = py::none(), "copy"_a = py::none())
      .def(
          "rref", [](const GFMatrix& self) { return self.rref(); }, "Reduced row echelon form")
      .def("rank", &GFMatrix::rank)
      .def("inv", &GFMatrix::inverse)
      .def("null_space", &GFMatrix::null_space, "Rows are a basis of {x : A x^T = 0}")
      .def("is_zero", &GFMatrix::is_zero)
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
  py::class_<PyDecodeResult>(
      pymodule, "DecodeResult",
      "message, codeword, corrected (symbols changed) and success. For a batch, "
      "corrected and success have one entry per frame.")
      .def_readonly("message", &PyDecodeResult::message)
      .def_readonly("codeword", &PyDecodeResult::codeword)
      .def_readonly("corrected", &PyDecodeResult::corrected)
      .def_readonly("success", &PyDecodeResult::success)
      .def("__repr__", [](const PyDecodeResult& self) {
        return py::str("DecodeResult(success={}, corrected={}, message={})")
            .format(self.success, self.corrected, self.message);
      });

  py::class_<BlockCode, std::shared_ptr<BlockCode>>(pymodule, "BlockCode",
                                                    "Base class of every code.")
      .def_property_readonly("codeword_length", &BlockCode::codeword_length)
      .def_property_readonly("message_length", &BlockCode::message_length)
      .def_property_readonly("rate", &BlockCode::rate)
      .def_property_readonly("field", &BlockCode::field, "Symbol alphabet; GF(2) for binary codes")
      .def_property_readonly("bits_per_symbol", &BlockCode::bits_per_symbol)
      .def_property_readonly("name", &BlockCode::name)
      .def("encode", &encode, "message"_a,
           "Encode symbols of shape (message_length,) or (frames, message_length)")
      .def("decode", &decode, "received"_a,
           "Hard-decision decode symbols of shape (codeword_length,) or (frames, codeword_length)")
      .def("decode_llr", &decode_llr, "llr"_a,
           "Decode LLRs, log(P(0)/P(1)), with codeword_length * bits_per_symbol values on "
           "the last axis")
      .def("__repr__", &BlockCode::name);

  py::class_<LinearBlockCode, BlockCode, std::shared_ptr<LinearBlockCode>>(
      pymodule, "LinearBlockCode",
      "A code from its generator matrix, decoded with a syndrome table.")
      .def(py::init([](const py::object& generator) {
             return std::make_shared<LinearBlockCode>(matrix_or_binary(generator));
           }),
           "generator_matrix"_a)
      .def_static(
          "from_parity_check",
          [](const py::object& parity_check) {
            return LinearBlockCode::from_parity_check(matrix_or_binary(parity_check));
          },
          "parity_check_matrix"_a)
      .def_property_readonly("generator_matrix", &LinearBlockCode::generator_matrix,
                             "Shape (message_length, codeword_length)")
      .def_property_readonly("parity_check_matrix", &LinearBlockCode::parity_check_matrix,
                             "Shape (codeword_length - message_length, codeword_length)")
      .def_property_readonly("correctable_errors", &LinearBlockCode::correctable_errors,
                             "Symbol errors that are always corrected")
      .def_property_readonly("is_systematic", &LinearBlockCode::is_systematic)
      .def(
          "syndrome",
          [](const LinearBlockCode& self, const py::object& word) {
            const auto syndrome = self.syndrome(to_symbols(word).data);
            return from_symbols(syndrome, {static_cast<py::ssize_t>(syndrome.size())},
                                self.bits_per_symbol());
          },
          "received"_a, "parity_check_matrix times the received word")
      .def(
          "is_codeword",
          [](const LinearBlockCode& self, const py::object& word) {
            return self.is_codeword(to_symbols(word).data);
          },
          "word"_a)
      .def("minimum_distance", &LinearBlockCode::minimum_distance,
           py::call_guard<py::gil_scoped_release>(),
           "By enumerating every codeword; needs message_length * bits_per_symbol <= 20");

  py::class_<HammingCode, LinearBlockCode, std::shared_ptr<HammingCode>>(
      pymodule, "HammingCode",
      "Hamming code of length 2^parity_bits - 1, which corrects one error.")
      .def(py::init<int, std::uint32_t>(), "parity_bits"_a, "primitive_poly"_a = 0)
      .def_property_readonly("parity_bits", &HammingCode::parity_bits);

  py::class_<CyclicCode, LinearBlockCode, std::shared_ptr<CyclicCode>>(
      pymodule, "CyclicCode",
      "Cyclic code from its generator polynomial: a GFPoly, or a bit mask over GF(2).")
      .def(py::init([](int codeword_length, const py::object& generator) {
             return std::make_shared<CyclicCode>(codeword_length, poly_or_mask(generator));
           }),
           "codeword_length"_a, "generator_poly"_a)
      .def_property_readonly("generator_poly", &CyclicCode::generator_poly)
      .def_property_readonly("check_poly", &CyclicCode::check_poly, "h(x) = (x^n - 1) / g(x)")
      .def_static(
          "generator_matrix_from_poly",
          [](int codeword_length, const py::object& generator, bool systematic) {
            return CyclicCode::generator_matrix_from_poly(codeword_length, poly_or_mask(generator),
                                                          systematic);
          },
          "codeword_length"_a, "generator_poly"_a, "systematic"_a = true)
      .def_static(
          "parity_check_matrix_from_poly",
          [](int codeword_length, const py::object& generator, bool systematic) {
            return CyclicCode::parity_check_matrix_from_poly(codeword_length,
                                                             poly_or_mask(generator), systematic);
          },
          "codeword_length"_a, "generator_poly"_a, "systematic"_a = true);

  py::class_<BCHCode, CyclicCode, std::shared_ptr<BCHCode>>(
      pymodule, "BCHCode",
      "Binary BCH code. Its generator polynomial has consecutive roots from beta^first_root.")
      .def(py::init<int, int, std::uint32_t, int>(), "codeword_length"_a, "correctable_errors"_a,
           "primitive_poly"_a = 0, "first_root"_a = 1)
      .def_static(
          "from_generator_poly",
          [](int codeword_length, const py::object& generator, std::uint32_t primitive_poly) {
            return BCHCode::from_generator_poly(codeword_length, poly_or_mask(generator),
                                                primitive_poly);
          },
          "codeword_length"_a, "generator_poly"_a, "primitive_poly"_a = 0)
      .def_property_readonly("locator_field", &BCHCode::locator_field)
      .def_property_readonly("designed_distance", &BCHCode::designed_distance)
      .def_property_readonly("first_root", &BCHCode::first_root);

  py::class_<ReedSolomonCode, BCHCode, std::shared_ptr<ReedSolomonCode>>(
      pymodule, "ReedSolomonCode",
      "Reed-Solomon code over `field`, with consecutive roots from beta^first_root. "
      "codeword_length must divide 2^degree - 1.")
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
      pymodule, "ShortenedCode",
      "Drops the first `shortened_by` message symbols of a systematic code.")
      .def(py::init([hold](const std::shared_ptr<LinearBlockCode>& base, int shortened_by) {
             return std::make_shared<ShortenedCode>(hold(base), shortened_by);
           }),
           "base"_a, "shortened_by"_a);
  py::class_<ExtendedCode, LinearBlockCode, std::shared_ptr<ExtendedCode>>(
      pymodule, "ExtendedCode", "Adds an overall parity symbol to a systematic code.")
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
      "symbols"_a, "bits_per_symbol"_a, "Expand the last axis into bits, MSB first");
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
      "bits"_a, "bits_per_symbol"_a, "Pack the last axis into symbols, MSB first");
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
  py::enum_<LlrMethod>(pymodule, "LlrMethod")
      .value("EXACT", LlrMethod::Exact)
      .value("MAX_LOG", LlrMethod::MaxLog);
  py::enum_<Demapper>(pymodule, "Demapper")
      .value("HARD", Demapper::Hard)
      .value("LLR_EXACT", Demapper::LlrExact)
      .value("LLR_MAX_LOG", Demapper::LlrMaxLog);

  py::class_<Modulation, std::shared_ptr<Modulation>>(pymodule, "Modulation")
      .def_property_readonly("name", &Modulation::name)
      .def_property_readonly("bits_per_symbol", &Modulation::bits_per_symbol)
      .def_property_readonly(
          "constellation", [](const Modulation& self) { return to_array(self.constellation()); },
          "Points indexed by label, first bit as MSB")
      .def(
          "modulate",
          [](const Modulation& self, const py::object& bits) {
            const SymbolArray input = to_symbols(bits);
            if (input.shape.size() != 1) {
              throw py::value_error("expected a one-dimensional array of bits");
            }
            return to_array(self.modulate(input.data));
          },
          "bits"_a, "Bits to unit-energy complex symbols")
      .def(
          "demodulate_hard",
          [](const Modulation& self, const ComplexArray& received) {
            const auto bits = self.demodulate_hard(flat(received));
            return from_symbols(bits, {static_cast<py::ssize_t>(bits.size())}, 1);
          },
          "received"_a)
      .def(
          "demodulate_llr",
          [](const Modulation& self, const ComplexArray& received, double noise_variance,
             LlrMethod method) {
            return to_array(self.demodulate_llr(flat(received), noise_variance, method));
          },
          "received"_a, "noise_variance"_a, "method"_a = LlrMethod::Exact,
          "LLR = log(P(b=0)/P(b=1)); positive means 0")
      .def("__repr__", &Modulation::name);
  py::class_<SquareQam, Modulation, std::shared_ptr<SquareQam>>(pymodule, "SquareQam")
      .def(py::init<int>(), "bits_per_axis"_a);
  py::class_<Qpsk, SquareQam, std::shared_ptr<Qpsk>>(pymodule, "QPSK").def(py::init<>());
  py::class_<Qam16, SquareQam, std::shared_ptr<Qam16>>(pymodule, "QAM16").def(py::init<>());

  py::class_<AwgnChannel>(pymodule, "AwgnChannel",
                          "Complex Gaussian channel with the given Es/N0, for Es = 1.")
      .def(py::init<double, std::uint64_t>(), "es_n0_db"_a, "seed"_a = 0)
      .def_property("es_n0_db", &AwgnChannel::es_n0_db, &AwgnChannel::set_es_n0_db)
      .def_property_readonly("noise_variance", &AwgnChannel::noise_variance,
                             "Total noise variance over I and Q")
      .def("reseed", &AwgnChannel::reseed, "seed"_a)
      .def(
          "transmit",
          [](AwgnChannel& self, const ComplexArray& symbols) {
            return to_array(self.transmit(flat(symbols)));
          },
          "symbols"_a);

  pymodule.def("ebn0_to_esn0_db", &ebn0_to_esn0_db, "eb_n0_db"_a, "rate"_a, "bits_per_symbol"_a);
  pymodule.def("esn0_to_ebn0_db", &esn0_to_ebn0_db, "es_n0_db"_a, "rate"_a, "bits_per_symbol"_a);

  py::class_<SimulationResult>(pymodule, "SimulationResult", "Raw error counts of one SNR point.")
      .def_readonly("frames", &SimulationResult::frames)
      .def_readonly("frame_errors", &SimulationResult::frame_errors)
      .def_readonly("undetected_errors", &SimulationResult::undetected_errors)
      .def_readonly("info_bits", &SimulationResult::info_bits)
      .def_readonly("info_bit_errors", &SimulationResult::info_bit_errors)
      .def_readonly("info_bit_errors_sq", &SimulationResult::info_bit_errors_sq)
      .def_readonly("channel_bits", &SimulationResult::channel_bits)
      .def_readonly("channel_bit_errors", &SimulationResult::channel_bit_errors);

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
      "Count errors at one Es/N0. The result does not depend on `threads`.");
}

}  // namespace

PYBIND11_MODULE(_core, pymodule) {
  pymodule.doc() = "C++ core of fec_bench";
  bind_galois(pymodule);
  bind_codes(pymodule);
  bind_link(pymodule);
}
