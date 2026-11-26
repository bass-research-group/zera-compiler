// RUN: %clang_cc1 -std=c++17 -fopencilk -fopencilk-kitsune -fsyntax-only -verify %s

void invalid_targets(int *a, int n) {
  [[tapir::target("unknown")]] // expected-error {{unknown tapir target 'unknown'}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[tapir::target(1)]] // expected-error {{expected string literal as argument of 'target' attribute}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[tapir::target(n)]] // expected-error {{'target' attribute requires a string}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[tapir::target("cuda")]] // expected-error {{tapir target attribute on unsupported statement}}
  for (int i = 0; i < n; ++i)
    a[i] = i;

  [[tapir::deferred_sync]] // expected-error {{'deferred_sync' attribute only applies to 'parallel for' statements}}
  for (int i = 0; i < n; ++i)
    a[i] = i;
}

void invalid_zera_attributes(int *a, int n) {
  [[zera::target("unknown")]] // expected-error {{unknown zera target 'unknown'}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::target(1)]] // expected-error {{expected string literal as argument of 'target' attribute}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::target(n)]] // expected-error {{'target' attribute requires a string}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::target("gpu")]] // expected-error {{zera target attribute on unsupported statement}}
  for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::deferred_sync]] // expected-error {{'deferred_sync' attribute only applies to 'parallel for' statements}}
  for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::grain_size(8)]] // expected-error {{'grain_size' attribute only applies to 'parallel for' statements}}
  for (int i = 0; i < n; ++i)
    a[i] = i;

  [[zera::grain_size(0)]] // expected-error {{invalid value '0'; must be positive}}
  _Cilk_for (int i = 0; i < n; ++i)
    a[i] = i;
}
