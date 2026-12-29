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
  if (input.size() > 0 && kind != 'i' && kind != 'u' && kind != 'b')
    throw py::type_error("expected an array of integers");
  const auto wide = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(input);
  if (!wide) throw py::error_already_set();
  SymbolArray out;
  out.shape.assign(wide.shape(), wide.shape() + wide.ndim());
  out.data.resize(static_cast<std::size_t>(wide.size()));
  for (std::size_t i = 0; i < out.data.size(); ++i) {
    const std::int64_t v = wide.data()[i];
    if (v < 0 || v > 0xFFFF) throw py::value_error("symbol out of range: " + std::to_string(v));
    out.data[i] = static_cast<Symbol>(v);
  }
  return out;
}

/// uint8 when the alphabet fits, uint16 otherwise.
py::array from_symbols(std::span<const Symbol> data, const std::vector<py::ssize_t>& shape, int bits) {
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
  if ((shape.size() != 1 && shape.size() != 2) || shape.back() != length)
    throw py::value_error("expected shape (" + std::to_string(length) + ",) or (frames, " +
                          std::to_string(length) + ")");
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
  const SymbolArray in = to_symbols(messages);
  const std::size_t frames = frame_count(in.shape, code.k());
  const auto k = static_cast<std::size_t>(code.k());
  std::vector<Symbol> out;
  {
    py::gil_scoped_release release;
    out.reserve(frames * static_cast<std::size_t>(code.n()));
    for (std::size_t f = 0; f < frames; ++f) {
      const auto word = code.encode(std::span(in.data).subspan(f * k, k));
      out.insert(out.end(), word.begin(), word.end());
    }
  }
  return from_symbols(out, with_last(in.shape, code.n()), code.bits_per_symbol());
}

template <typename DecodeFrame>
PyDecodeResult decode_batch(const BlockCode& code, const std::vector<py::ssize_t>& shape,
                            std::size_t frames, DecodeFrame decode_frame) {
  std::vector<DecodeResult> results(frames);
  {
    py::gil_scoped_release release;
    for (std::size_t f = 0; f < frames; ++f) results[f] = decode_frame(f);
  }
  std::vector<Symbol> messages, codewords;
  for (const DecodeResult& r : results) {
    messages.insert(messages.end(), r.message.begin(), r.message.end());
    codewords.insert(codewords.end(), r.codeword.begin(), r.codeword.end());
  }
  PyDecodeResult out;
  out.message = from_symbols(messages, with_last(shape, code.k()), code.bits_per_symbol());
  out.codeword = from_symbols(codewords, with_last(shape, code.n()), code.bits_per_symbol());
  if (shape.size() == 1) {
    out.corrected = py::int_(results[0].corrected);
    out.success = py::bool_(results[0].success);
    return out;
  }
  py::array_t<std::int64_t> corrected(static_cast<py::ssize_t>(frames));
  py::array_t<bool> success(static_cast<py::ssize_t>(frames));
  for (std::size_t f = 0; f < frames; ++f) {
    corrected.mutable_data()[f] = results[f].corrected;
    success.mutable_data()[f] = results[f].success;
  }
  out.corrected = std::move(corrected);
  out.success = std::move(success);
  return out;
}

PyDecodeResult decode(const BlockCode& code, const py::object& received) {
  const SymbolArray in = to_symbols(received);
  const auto n = static_cast<std::size_t>(code.n());
  return decode_batch(code, in.shape, frame_count(in.shape, code.n()), [&](std::size_t f) {
    return code.decode(std::span(in.data).subspan(f * n, n));
  });
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ComplexArray = py::array_t<Complex, py::array::c_style | py::array::forcecast>;

PyDecodeResult decode_llr(const BlockCode& code, const DoubleArray& llr) {
  const std::vector<py::ssize_t> shape(llr.shape(), llr.shape() + llr.ndim());
  const int length = code.n() * code.bits_per_symbol();
  const std::size_t frames = frame_count(shape, length);
  const double* data = llr.data();
  const auto width = static_cast<std::size_t>(length);
  return decode_batch(code, shape, frames, [&, data](std::size_t f) {
    return code.decode_llr(std::span(data + f * width, width));
  });
}

// ---------------------------------------------------------------------------
// Fields, polynomials and matrices
// ---------------------------------------------------------------------------

Symbol checked(const GaloisField& gf, std::int64_t v) {
  if (v < 0 || !gf.contains(static_cast<std::uint64_t>(v)))
    throw py::value_error(std::to_string(v) + " is not an element of " + gf.to_string());
  return static_cast<Symbol>(v);
}

/// Element-wise f(a, b) on integers or arrays, with broadcasting.
template <typename F>
py::object elementwise(const GaloisField& gf, const py::object& a, const py::object& b, F f) {
  const auto integers = [](const py::object& o) {
    const py::array array = py::array::ensure(o);
    if (!array || (array.dtype().kind() != 'i' && array.dtype().kind() != 'u')) {
      PyErr_Clear();
      throw py::type_error("expected integers");
    }
    return py::array_t<std::int64_t>::ensure(array);
  };
  return py::vectorize([gf, f](std::int64_t x, std::int64_t y) -> std::int64_t { return f(gf, x, y); })(
      integers(a), integers(b));
}

GFPoly poly_from_object(const GaloisField& field, const py::object& coeffs) {
  SymbolArray in = to_symbols(coeffs);
  if (in.shape.size() != 1) throw py::value_error("coefficients must be one-dimensional");
  return GFPoly(field, std::move(in.data));
}

GFPoly poly_from_int(const py::int_& mask) {  // any size, not limited to 64 bits
  if (mask < py::int_(0)) throw py::value_error("the bit mask must not be negative");
  const auto digits = py::str("{:b}").format(mask).cast<std::string>();
  std::vector<Symbol> coeffs;
  for (char c : digits) coeffs.push_back(c == '1');
  return GFPoly(GaloisField(1), std::move(coeffs));
}

/// A GFPoly, or an integer bit mask for a polynomial over GF(2).
GFPoly poly_or_mask(const py::object& g) {
  return py::isinstance<py::int_>(g) ? poly_from_int(g.cast<py::int_>()) : g.cast<GFPoly>();
}

GFMatrix matrix_from_object(const GaloisField& field, const py::object& rows) {
  SymbolArray in = to_symbols(rows);
  if (in.shape.size() != 2) throw py::value_error("expected a two-dimensional array");
  return GFMatrix(field, static_cast<std::size_t>(in.shape[0]), static_cast<std::size_t>(in.shape[1]),
                  std::move(in.data));
}

py::array matrix_to_numpy(const GFMatrix& a) {
  return from_symbols(a.data(), {static_cast<py::ssize_t>(a.rows()), static_cast<py::ssize_t>(a.cols())},
                      a.field().m());
}

/// A GFMatrix, or an array of 0s and 1s for a matrix over GF(2).
GFMatrix matrix_or_binary(const py::object& a) {
  return py::isinstance<GFMatrix>(a) ? a.cast<GFMatrix>() : matrix_from_object(GaloisField(1), a);
}

void bind_galois(py::module_& m) {
  py::class_<GaloisField>(m, "GaloisField",
                          "The field GF(2^m) built from a primitive polynomial given as a bit mask, "
                          "e.g. GaloisField(8, 0x11D). Call it to make elements: gf(5).")
      .def(py::init<int, std::uint32_t>(), "m"_a, "primitive_poly"_a = 0)
      .def_property_readonly("m", &GaloisField::m)
      .def_property_readonly("order", &GaloisField::order, "Number of elements, 2^m")
      .def_property_readonly("primitive_poly", &GaloisField::primitive_poly)
      .def_property_readonly("alpha", &GaloisField::alpha, "The primitive element")
      .def("__call__", [](const GaloisField& gf, std::int64_t v) { return gf(checked(gf, v)); }, "value"_a)
      .def("exp", [](const GaloisField& gf, std::int64_t e) { return gf(gf.exp(e)); }, "e"_a, "alpha**e")
      .def("add", [](const GaloisField& f, const py::object& a, const py::object& b) {
             return elementwise(f, a, b, [](const GaloisField& gf, std::int64_t x, std::int64_t y) {
               return GaloisField::add(checked(gf, x), checked(gf, y)); });
           }, "a"_a, "b"_a, "Element-wise sum of integer arrays")
      .def("mul", [](const GaloisField& f, const py::object& a, const py::object& b) {
             return elementwise(f, a, b, [](const GaloisField& gf, std::int64_t x, std::int64_t y) {
               return gf.mul(checked(gf, x), checked(gf, y)); });
           }, "a"_a, "b"_a, "Element-wise product of integer arrays")
      .def("div", [](const GaloisField& f, const py::object& a, const py::object& b) {
             return elementwise(f, a, b, [](const GaloisField& gf, std::int64_t x, std::int64_t y) {
               return gf.div(checked(gf, x), checked(gf, y)); });
           }, "a"_a, "b"_a, "Element-wise quotient of integer arrays")
      .def("pow", [](const GaloisField& f, const py::object& a, const py::object& e) {
             return elementwise(f, a, e, [](const GaloisField& gf, std::int64_t x, std::int64_t y) {
               return gf.pow(checked(gf, x), y); });
           }, "a"_a, "e"_a, "Element-wise power, with integer exponents of any sign")
      .def("log", [](const GaloisField& f, const py::object& a) {
             return elementwise(f, a, py::int_(0), [](const GaloisField& gf, std::int64_t x, std::int64_t) {
               return gf.log(checked(gf, x)); });
           }, "a"_a, "Element-wise discrete logarithm base alpha")
      .def("__eq__", [](const GaloisField& a, const GaloisField& b) { return a == b; }, py::is_operator())
      .def("__hash__", [](const GaloisField& a) { return py::hash(py::make_tuple(a.m(), a.primitive_poly())); })
      .def("__repr__", &GaloisField::to_string);

  py::class_<GFElement>(m, "GFElement", "An element of a GaloisField, with + - * / and **.")
      .def(py::init([](const GaloisField& gf, std::int64_t v) { return gf(checked(gf, v)); }), "field"_a, "value"_a)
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
      .def("__pow__", &GFElement::pow, "e"_a)
      .def(py::self == py::self)
      .def("__hash__", [](const GFElement& a) {
        return py::hash(py::make_tuple(a.field().m(), a.field().primitive_poly(), a.value()));
      })
      .def("__int__", &GFElement::value)
      .def("__index__", &GFElement::value)
      .def("__bool__", [](const GFElement& a) { return !a.is_zero(); })
      .def("__repr__", &GFElement::to_string);

  py::class_<GFPoly>(m, "GFPoly",
                     "A polynomial over a GaloisField. Coefficients go from the highest degree down.")
      .def(py::init(&poly_from_object), "field"_a, "coeffs"_a)
      .def_static("from_int", &poly_from_int, "mask"_a, "Over GF(2), from a bit mask: 0b1011 is x^3 + x + 1")
      .def_static("from_roots", [](const GaloisField& f, const py::object& r) {
             const auto roots = to_symbols(r).data;
             for (Symbol x : roots) checked(f, x);
             return GFPoly::from_roots(f, roots);
           }, "field"_a, "roots"_a)
      .def_property_readonly("field", &GFPoly::field)
      .def_property_readonly("degree", &GFPoly::degree, "Degree, or -1 for the zero polynomial")
      .def_property_readonly("coeffs", [](const GFPoly& p) {
        const auto c = p.coeffs();
        return from_symbols(c, {static_cast<py::ssize_t>(c.size())}, p.field().m());
      })
      .def("__call__", [](const GFPoly& p, const GFElement& x) { return p(x); }, "x"_a)
      .def("derivative", &GFPoly::derivative)
      .def("monic", &GFPoly::monic)
      .def("gcd", [](const GFPoly& a, const GFPoly& b) { return gcd(a, b); }, "other"_a)
      .def(py::self + py::self)
      .def(py::self - py::self)
      .def(py::self * py::self)
      .def("__floordiv__", [](const GFPoly& a, const GFPoly& b) { return a / b; }, py::is_operator())
      .def("__mod__", [](const GFPoly& a, const GFPoly& b) { return a % b; }, py::is_operator())
      .def("__divmod__", &GFPoly::divmod)
      .def(py::self == py::self)
      .def("__str__", &GFPoly::to_string)
      .def("__repr__", [](const GFPoly& p) {
        return "GFPoly(" + p.to_string() + " over GF(2^" + std::to_string(p.field().m()) + "))";
      });

  py::class_<GFMatrix>(m, "GFMatrix", "A dense matrix over a GaloisField.")
      .def(py::init(&matrix_from_object), "field"_a, "rows"_a)
      .def_static("identity", &GFMatrix::identity, "field"_a, "n"_a)
      .def_property_readonly("field", &GFMatrix::field)
      .def_property_readonly("shape", [](const GFMatrix& a) { return py::make_tuple(a.rows(), a.cols()); })
      .def_property_readonly("T", &GFMatrix::transpose)
      .def("to_numpy", &matrix_to_numpy)
      .def("__array__", [](const GFMatrix& a, const py::object& dtype, const py::object&) -> py::object {
             const py::array array = matrix_to_numpy(a);
             return dtype.is_none() ? py::object(array) : array.attr("astype")(dtype);
           }, "dtype"_a = py::none(), "copy"_a = py::none())
      .def("rref", [](const GFMatrix& a) { return a.rref(); }, "Reduced row echelon form")
      .def("rank", &GFMatrix::rank)
      .def("inv", &GFMatrix::inverse)
      .def("null_space", &GFMatrix::null_space, "Rows are a basis of {x : A x^T = 0}")
      .def("is_zero", &GFMatrix::is_zero)
      .def(py::self + py::self)
      .def("__matmul__", [](const GFMatrix& a, const GFMatrix& b) { return a * b; }, py::is_operator())
      .def(py::self == py::self)
      .def("__repr__", [](const GFMatrix& a) {
        return "GFMatrix(" + std::to_string(a.rows()) + "x" + std::to_string(a.cols()) + " over GF(2^" +
               std::to_string(a.field().m()) + "))";
      });
}

void bind_codes(py::module_& m) {
  py::class_<PyDecodeResult>(m, "DecodeResult",
                             "message, codeword, corrected (symbols changed) and success. For a batch, "
                             "corrected and success have one entry per frame.")
      .def_readonly("message", &PyDecodeResult::message)
      .def_readonly("codeword", &PyDecodeResult::codeword)
      .def_readonly("corrected", &PyDecodeResult::corrected)
      .def_readonly("success", &PyDecodeResult::success)
      .def("__repr__", [](const PyDecodeResult& r) {
        return py::str("DecodeResult(success={}, corrected={}, message={})").format(r.success, r.corrected, r.message);
      });

  py::class_<BlockCode, std::shared_ptr<BlockCode>>(m, "BlockCode", "Base class of every code.")
      .def_property_readonly("n", &BlockCode::n)
      .def_property_readonly("k", &BlockCode::k)
      .def_property_readonly("rate", &BlockCode::rate)
      .def_property_readonly("field", &BlockCode::field, "Symbol alphabet; GF(2) for binary codes")
      .def_property_readonly("bits_per_symbol", &BlockCode::bits_per_symbol)
      .def_property_readonly("name", &BlockCode::name)
      .def("encode", &encode, "message"_a, "Encode symbols of shape (k,) or (frames, k)")
      .def("decode", &decode, "received"_a, "Hard-decision decode symbols of shape (n,) or (frames, n)")
      .def("decode_llr", &decode_llr, "llr"_a,
           "Decode LLRs, log(P(0)/P(1)), of shape (n*bits_per_symbol,) or (frames, n*bits_per_symbol)")
      .def("__repr__", &BlockCode::name);

  py::class_<LinearBlockCode, BlockCode, std::shared_ptr<LinearBlockCode>>(
      m, "LinearBlockCode", "A code from its generator matrix, decoded with a syndrome table.")
      .def(py::init([](const py::object& g) { return std::make_shared<LinearBlockCode>(matrix_or_binary(g)); }),
           "generator_matrix"_a)
      .def_static("from_parity_check", [](const py::object& h) {
             return LinearBlockCode::from_parity_check(matrix_or_binary(h));
           }, "parity_check_matrix"_a)
      .def_property_readonly("G", &LinearBlockCode::generator_matrix, "Generator matrix, k x n")
      .def_property_readonly("H", &LinearBlockCode::parity_check_matrix, "Parity-check matrix, (n-k) x n")
      .def_property_readonly("t", &LinearBlockCode::t, "Correctable symbol errors")
      .def_property_readonly("is_systematic", &LinearBlockCode::is_systematic)
      .def("syndrome", [](const LinearBlockCode& c, const py::object& r) {
             const auto s = c.syndrome(to_symbols(r).data);
             return from_symbols(s, {static_cast<py::ssize_t>(s.size())}, c.bits_per_symbol());
           }, "received"_a, "H r^T")
      .def("is_codeword", [](const LinearBlockCode& c, const py::object& r) {
             return c.is_codeword(to_symbols(r).data);
           }, "word"_a)
      .def("minimum_distance", &LinearBlockCode::minimum_distance, py::call_guard<py::gil_scoped_release>(),
           "By enumerating every codeword; needs k*bits_per_symbol <= 20");

  py::class_<HammingCode, LinearBlockCode, std::shared_ptr<HammingCode>>(
      m, "HammingCode", "Hamming code (2^r - 1, 2^r - 1 - r).")
      .def(py::init<int, std::uint32_t>(), "r"_a, "primitive_poly"_a = 0)
      .def_property_readonly("r", &HammingCode::r);

  py::class_<CyclicCode, LinearBlockCode, std::shared_ptr<CyclicCode>>(
      m, "CyclicCode", "Cyclic code of length n from g(x): a GFPoly, or a bit mask over GF(2).")
      .def(py::init([](int n, const py::object& g) { return std::make_shared<CyclicCode>(n, poly_or_mask(g)); }),
           "n"_a, "generator_poly"_a)
      .def_property_readonly("generator_poly", &CyclicCode::generator_poly)
      .def_property_readonly("check_poly", &CyclicCode::check_poly, "h(x) = (x^n - 1) / g(x)")
      .def_static("generator_matrix_from_poly", [](int n, const py::object& g, bool systematic) {
             return CyclicCode::generator_matrix_from_poly(n, poly_or_mask(g), systematic);
           }, "n"_a, "generator_poly"_a, "systematic"_a = true)
      .def_static("parity_check_matrix_from_poly", [](int n, const py::object& g, bool systematic) {
             return CyclicCode::parity_check_matrix_from_poly(n, poly_or_mask(g), systematic);
           }, "n"_a, "generator_poly"_a, "systematic"_a = true);

  py::class_<BCHCode, CyclicCode, std::shared_ptr<BCHCode>>(
      m, "BCHCode", "Binary BCH code of length n correcting t errors, with first root beta^b.")
      .def(py::init<int, int, std::uint32_t, int>(), "n"_a, "t"_a, "primitive_poly"_a = 0, "b"_a = 1)
      .def_static("from_generator_poly", [](int n, const py::object& g, std::uint32_t p) {
             return BCHCode::from_generator_poly(n, poly_or_mask(g), p);
           }, "n"_a, "generator_poly"_a, "primitive_poly"_a = 0)
      .def_property_readonly("locator_field", &BCHCode::locator_field)
      .def_property_readonly("designed_distance", &BCHCode::designed_distance)
      .def_property_readonly("first_root", &BCHCode::first_root);

  py::class_<ReedSolomonCode, BCHCode, std::shared_ptr<ReedSolomonCode>>(
      m, "ReedSolomonCode", "Reed-Solomon code over `field`, with first root beta^b. n must divide 2^m - 1.")
      .def(py::init([](int n, int k, const std::optional<GaloisField>& field, int b) {
             if (field) return std::make_shared<ReedSolomonCode>(n, k, *field, b);
             return std::make_shared<ReedSolomonCode>(n, k, ReedSolomonCode(n, k).field(), b);
           }), "n"_a, "k"_a, "field"_a = py::none(), "b"_a = 1);

  const auto hold = [](const std::shared_ptr<LinearBlockCode>& c) { return std::shared_ptr<const LinearBlockCode>(c); };
  py::class_<ShortenedCode, LinearBlockCode, std::shared_ptr<ShortenedCode>>(
      m, "ShortenedCode", "Drops the first s message symbols of a systematic code.")
      .def(py::init([hold](const std::shared_ptr<LinearBlockCode>& c, int s) {
             return std::make_shared<ShortenedCode>(hold(c), s);
           }), "base"_a, "s"_a);
  py::class_<ExtendedCode, LinearBlockCode, std::shared_ptr<ExtendedCode>>(
      m, "ExtendedCode", "Adds an overall parity symbol to a systematic code.")
      .def(py::init([hold](const std::shared_ptr<LinearBlockCode>& c) {
             return std::make_shared<ExtendedCode>(hold(c));
           }), "base"_a);

  m.def("symbols_to_bits", [](const py::object& symbols, int bits) {
          SymbolArray in = to_symbols(symbols);
          if (in.shape.empty()) throw py::value_error("expected an array");
          return from_symbols(symbols_to_bits(in.data, bits), with_last(in.shape, in.shape.back() * bits), 1);
        }, "symbols"_a, "bits_per_symbol"_a, "Expand the last axis into bits, MSB first");
  m.def("bits_to_symbols", [](const py::object& b, int bits) {
          SymbolArray in = to_symbols(b);
          if (in.shape.empty() || bits < 1 || in.shape.back() % bits)
            throw py::value_error("the last axis must be a multiple of bits_per_symbol");
          return from_symbols(bits_to_symbols(in.data, bits), with_last(in.shape, in.shape.back() / bits), bits);
        }, "bits"_a, "bits_per_symbol"_a, "Pack the last axis into symbols, MSB first");
}

template <typename T>
py::array to_array(const std::vector<T>& v) {
  return py::array_t<T>(static_cast<py::ssize_t>(v.size()), v.data());
}

std::span<const Complex> flat(const ComplexArray& a) {
  if (a.ndim() != 1) throw py::value_error("expected a one-dimensional array of symbols");
  return {a.data(), static_cast<std::size_t>(a.size())};
}

void bind_link(py::module_& m) {
  py::enum_<LlrMethod>(m, "LlrMethod").value("EXACT", LlrMethod::Exact).value("MAX_LOG", LlrMethod::MaxLog);
  py::enum_<Demapper>(m, "Demapper")
      .value("HARD", Demapper::Hard)
      .value("LLR_EXACT", Demapper::LlrExact)
      .value("LLR_MAX_LOG", Demapper::LlrMaxLog);

  py::class_<Modulation, std::shared_ptr<Modulation>>(m, "Modulation")
      .def_property_readonly("name", &Modulation::name)
      .def_property_readonly("bits_per_symbol", &Modulation::bits_per_symbol)
      .def_property_readonly("constellation", [](const Modulation& q) { return to_array(q.constellation()); },
                             "Points indexed by label, first bit as MSB")
      .def("modulate", [](const Modulation& q, const py::object& bits) {
             const SymbolArray in = to_symbols(bits);
             if (in.shape.size() != 1) throw py::value_error("expected a one-dimensional array of bits");
             return to_array(q.modulate(in.data));
           }, "bits"_a, "Bits to unit-energy complex symbols")
      .def("demodulate_hard", [](const Modulation& q, const ComplexArray& y) {
             const auto bits = q.demodulate_hard(flat(y));
             return from_symbols(bits, {static_cast<py::ssize_t>(bits.size())}, 1);
           }, "received"_a)
      .def("demodulate_llr", [](const Modulation& q, const ComplexArray& y, double n0, LlrMethod method) {
             return to_array(q.demodulate_llr(flat(y), n0, method));
           }, "received"_a, "n0"_a, "method"_a = LlrMethod::Exact, "LLR = log(P(b=0)/P(b=1)); positive means 0")
      .def("__repr__", &Modulation::name);
  py::class_<SquareQam, Modulation, std::shared_ptr<SquareQam>>(m, "SquareQam").def(py::init<int>(), "bits_per_axis"_a);
  py::class_<Qpsk, SquareQam, std::shared_ptr<Qpsk>>(m, "QPSK").def(py::init<>());
  py::class_<Qam16, SquareQam, std::shared_ptr<Qam16>>(m, "QAM16").def(py::init<>());

  py::class_<AwgnChannel>(m, "AwgnChannel", "Complex Gaussian channel with the given Es/N0, for Es = 1.")
      .def(py::init<double, std::uint64_t>(), "es_n0_db"_a, "seed"_a = 0)
      .def_property("es_n0_db", &AwgnChannel::es_n0_db, &AwgnChannel::set_es_n0_db)
      .def_property_readonly("n0", &AwgnChannel::n0, "Total noise variance over I and Q")
      .def("reseed", &AwgnChannel::reseed, "seed"_a)
      .def("transmit", [](AwgnChannel& c, const ComplexArray& x) { return to_array(c.transmit(flat(x))); }, "symbols"_a);

  m.def("ebn0_to_esn0_db", &ebn0_to_esn0_db, "eb_n0_db"_a, "rate"_a, "bits_per_symbol"_a);
  m.def("esn0_to_ebn0_db", &esn0_to_ebn0_db, "es_n0_db"_a, "rate"_a, "bits_per_symbol"_a);

  py::class_<SimulationResult>(m, "SimulationResult", "Raw error counts of one SNR point.")
      .def_readonly("frames", &SimulationResult::frames)
      .def_readonly("frame_errors", &SimulationResult::frame_errors)
      .def_readonly("undetected_errors", &SimulationResult::undetected_errors)
      .def_readonly("info_bits", &SimulationResult::info_bits)
      .def_readonly("info_bit_errors", &SimulationResult::info_bit_errors)
      .def_readonly("info_bit_errors_sq", &SimulationResult::info_bit_errors_sq)
      .def_readonly("channel_bits", &SimulationResult::channel_bits)
      .def_readonly("channel_bit_errors", &SimulationResult::channel_bit_errors);

  m.def("simulate", [](const BlockCode& code, const Modulation& modulation, double es_n0_db,
                       std::uint64_t min_frame_errors, std::uint64_t max_info_bits, std::uint64_t seed,
                       int threads, Demapper demapper) {
          const SimulationConfig config{es_n0_db, min_frame_errors, max_info_bits, seed, threads, demapper};
          bool interrupted = false;
          SimulationResult result;
          {
            py::gil_scoped_release release;
            result = simulate(code, modulation, config, [&] {  // lets Ctrl-C through
              const py::gil_scoped_acquire acquire;
              return interrupted = PyErr_CheckSignals() != 0;
            });
          }
          if (interrupted) throw py::error_already_set();
          return result;
        }, "code"_a, "modulation"_a, "es_n0_db"_a, "min_frame_errors"_a = 100, "max_info_bits"_a = 100'000'000,
        "seed"_a = 0, "threads"_a = 0, "demapper"_a = Demapper::Hard,
        "Count errors at one Es/N0. The result does not depend on `threads`.");
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "C++ core of fec_bench";
  bind_galois(m);
  bind_codes(m);
  bind_link(m);
}
