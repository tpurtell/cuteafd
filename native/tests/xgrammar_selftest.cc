#include "cuteafd_native.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iterator>
#include <string>

#ifndef CUTEAFD_XGRAMMAR_TEST_TOKENIZER
#error "CUTEAFD_XGRAMMAR_TEST_TOKENIZER is required"
#endif

namespace {

bool Allows(const uint32_t* mask, uint32_t token) {
  return (mask[token / 32] & (uint32_t{1} << (token % 32))) != 0;
}

}  // namespace

int main() {
  char error[2048] = {};
  const int32_t stops[] = {6};
  void* compiler = nullptr;
  assert(cuteafd_xgrammar_compiler_create(
             CUTEAFD_XGRAMMAR_TEST_TOKENIZER, 8, stops, 1, &compiler, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);
  assert(compiler != nullptr);
  assert(cuteafd_xgrammar_compiler_destroy(compiler) == CUTEAFD_STATUS_OK);
  compiler = nullptr;
  std::ifstream input(CUTEAFD_XGRAMMAR_TEST_TOKENIZER);
  const std::string document{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  assert(cuteafd_xgrammar_compiler_create_json(
             document.c_str(), 8, stops, 1, &compiler, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(compiler != nullptr);

  void* grammar = nullptr;
  assert(cuteafd_xgrammar_compile(
             compiler, CUTEAFD_XGRAMMAR_JSON_SCHEMA,
             R"({"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false})",
             1, &grammar, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(grammar != nullptr);

  void* matcher = nullptr;
  assert(cuteafd_xgrammar_matcher_create(grammar, &matcher, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);
  uint32_t mask[1] = {};
  int needs_mask = 0;
  assert(cuteafd_xgrammar_matcher_fill_bitmask(
             matcher, mask, 1, &needs_mask, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(needs_mask != 0);
  assert(Allows(mask, 1));
  assert(!Allows(mask, 4));

  int accepted = 0;
  assert(cuteafd_xgrammar_matcher_accept_token(
             matcher, 1, &accepted, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(accepted != 0);
  for (int whitespace = 0; whitespace < 16; ++whitespace) {
    accepted = 0;
    assert(cuteafd_xgrammar_matcher_accept_token(
               matcher, 7, &accepted, error, sizeof(error)) == CUTEAFD_STATUS_OK);
    assert(accepted != 0);
  }
  mask[0] = 0;
  assert(cuteafd_xgrammar_matcher_fill_bitmask(
             matcher, mask, 1, &needs_mask, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(!Allows(mask, 7));
  assert(Allows(mask, 2));

  assert(cuteafd_xgrammar_matcher_destroy(matcher) == CUTEAFD_STATUS_OK);
  matcher = nullptr;
  assert(cuteafd_xgrammar_matcher_create(grammar, &matcher, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);

  for (const uint32_t token : {1U, 2U, 3U, 4U, 5U}) {
    accepted = 0;
    assert(cuteafd_xgrammar_matcher_accept_token(
               matcher, token, &accepted, error, sizeof(error)) == CUTEAFD_STATUS_OK);
    assert(accepted != 0);
  }
  int completed = 0;
  assert(cuteafd_xgrammar_matcher_is_completed(
             matcher, &completed, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(completed != 0);
  mask[0] = 0;
  assert(cuteafd_xgrammar_matcher_fill_bitmask(
             matcher, mask, 1, &needs_mask, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(Allows(mask, 6));

  void* forked = nullptr;
  assert(cuteafd_xgrammar_matcher_fork(matcher, &forked, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);
  // Rollback restores state bit-identically to before speculative accepts.
  assert(cuteafd_xgrammar_matcher_rollback(forked, 0, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);
  assert(cuteafd_xgrammar_matcher_rollback(forked, 3, error, sizeof(error)) ==
         CUTEAFD_STATUS_OK);
  completed = 1;
  assert(cuteafd_xgrammar_matcher_is_completed(
             forked, &completed, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(completed == 0);
  uint32_t rolled_mask[1] = {};
  assert(cuteafd_xgrammar_matcher_fill_bitmask(
             forked, rolled_mask, 1, &needs_mask, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(Allows(rolled_mask, 3));
  assert(!Allows(rolled_mask, 5));
  for (const uint32_t token : {3U, 4U, 5U}) {
    accepted = 0;
    assert(cuteafd_xgrammar_matcher_accept_token(
               forked, token, &accepted, error, sizeof(error)) == CUTEAFD_STATUS_OK);
    assert(accepted != 0);
  }
  completed = 0;
  assert(cuteafd_xgrammar_matcher_is_completed(
             forked, &completed, error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(completed != 0);
  // Rolling back past saved history returns an internal error cleanly instead of aborting.
  assert(cuteafd_xgrammar_matcher_rollback(forked, 99, error, sizeof(error)) ==
         CUTEAFD_STATUS_INTERNAL_ERROR);
  assert(cuteafd_xgrammar_matcher_rollback(nullptr, 1, error, sizeof(error)) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_xgrammar_matcher_destroy(forked) == CUTEAFD_STATUS_OK);
  assert(cuteafd_xgrammar_matcher_destroy(matcher) == CUTEAFD_STATUS_OK);
  assert(cuteafd_xgrammar_grammar_destroy(grammar) == CUTEAFD_STATUS_OK);
  assert(cuteafd_xgrammar_compiler_destroy(compiler) == CUTEAFD_STATUS_OK);
  std::cout << "cuteafd_xgrammar_selftest: ok\n";
  return 0;
}
