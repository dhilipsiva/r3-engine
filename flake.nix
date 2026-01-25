{
  description = "r3-engine: 1.58-bit Ternary Inference Engine for AMD Zen 5";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, fenix }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      
      # We use the latest stable Rust, but you can switch to nightly if std::simd is needed later.
      rustToolchain = fenix.packages.${system}.stable.withComponents [
        "cargo"
        "clippy"
        "rust-src"
        "rustc"
        "rustfmt"
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = with pkgs; [
          rustToolchain
          rust-analyzer
          helix
          cargo-show-asm
          hyperfine
          hwloc         # The library
          pkg-config    # The linker helper
        ];

        # THE FIX: Tell the runtime where to find libhwloc.so in the Nix store
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.hwloc ];

        # Existing RUSTFLAGS...
        RUSTFLAGS = "-C target-cpu=znver5 -C target-feature=+avx512f,+avx512vpopcntdq";

        shellHook = ''
          echo "🚀 r3-engine dev environment loaded!"
          rustc --print target-features | grep avx512
        '';
      };
    };
}
