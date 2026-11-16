{
  description = "suzunaan: a browser playground for small language models";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      # Build with any Python package set: `ps.callPackage suzunaan.lib.package { }`, or
      # use the overlay, which adds `suzunaan` to every Python package set.
      package = { buildPythonPackage, setuptools, torch, pytestCheckHook }:
        buildPythonPackage {
          pname = "suzunaan";
          version = "0.1.0";
          pyproject = true;
          src = ./.;
          build-system = [ setuptools ];
          dependencies = [ torch ];
          nativeCheckInputs = [ pytestCheckHook ];
          pythonImportsCheck = [ "suzunaan" ];
        };
    in {
      lib.package = package;
      overlays.default = final: prev: {
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
          (pyfinal: pyprev: { suzunaan = pyfinal.callPackage package { }; })
        ];
      };
      packages = forAllSystems (pkgs: { default = pkgs.python3Packages.callPackage package { }; });
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [ (pkgs.python3.withPackages (ps: [ ps.torch ps.numpy ps.pytest ])) ];
        };
      });
    };
}
