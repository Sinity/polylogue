#![no_main]
libfuzzer_sys::fuzz_target!(|bytes: &[u8]| polylogue_fuzz::reference(bytes));
