{pkgs}: {
  deps = [
    pkgs.ninja
    pkgs.llvmPackages.clang-unwrapped
    pkgs.clang
    pkgs.cmake
  ];
}
