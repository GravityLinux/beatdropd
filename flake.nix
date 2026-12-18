{
  description = "Speaker safety and tuning daemon for Apple Silicon Macs";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    gravity-scripts = {
      url = "github:GravityLinux/scripts";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      gravity-scripts,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      packageFor =
        pkgs:
        pkgs.callPackage ./nix/package.nix {
          gravity-firmware = gravity-scripts.packages.${pkgs.stdenv.hostPlatform.system}.gravity-firmware;
        };
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          beatdropd = packageFor pkgs;
        in
        {
          inherit beatdropd;
          default = beatdropd;
        }
      );

      overlays.default = final: _prev: { beatdropd = final.callPackage ./nix/package.nix { }; };

      nixosModules.default =
        { pkgs, ... }:
        {
          imports = [ ./nix/module.nix ];
          services.beatdropd.package = lib.mkDefault (packageFor pkgs);
        };

      checks = forAllSystems (pkgs: {
        inherit (self.packages.${pkgs.stdenv.hostPlatform.system}) beatdropd;
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
