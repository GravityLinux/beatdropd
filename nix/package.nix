{
  lib,
  rustPlatform,
  pkg-config,
  makeWrapper,
  bashNonInteractive,
  pipewire,
  coreutils,
  gnugrep,
  gnused,
  util-linux,
  systemd,
  gravity-firmware,
}:
let
  cargo = lib.importTOML ../Cargo.toml;
in
rustPlatform.buildRustPackage {
  pname = cargo.package.name;
  inherit (cargo.package) version;

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.difference ../. (
      lib.fileset.unions [
        ../flake.nix
        ../flake.lock
        ../README.md
        ./.
      ]
    );
  };

  cargoLock.lockFile = ../Cargo.lock;

  # Gravity Linux ships the PipeWire bridge.
  buildFeatures = [ "pipewire" ];

  nativeBuildInputs = [
    pkg-config
    makeWrapper
  ];
  buildInputs = [
    bashNonInteractive
    pipewire
  ];

  postPatch = ''
    substituteInPlace deploy/beatdropd.service deploy/beatdropd-pipewire.service \
      --replace-fail /usr/bin/beatdropd "$out/bin/beatdropd"
    substituteInPlace deploy/beatdropd-setup.service deploy/beatdropd-setup-online.service \
      --replace-fail /usr/libexec/beatdropd-ensure-config "$out/libexec/beatdropd-ensure-config"
    substituteInPlace deploy/beatdropd-ensure-config \
      --replace-fail /usr/bin/gravity-beatdrop-extract ${lib.getExe' gravity-firmware "gravity-beatdrop-extract"} \
      --replace-fail /usr/share/gravity-scripts ${gravity-firmware}/share/gravity-scripts \
      --replace-fail /usr/bin/beatdropd "$out/bin/beatdropd"
  '';

  postInstall = ''
    install -Dm755 deploy/beatdropd-ensure-config -t "$out/libexec"
    install -Dm644 deploy/beatdropd.service deploy/beatdropd-setup.service \
      deploy/beatdropd-setup-online.service -t "$out/lib/systemd/system"
    install -Dm644 deploy/beatdropd-pipewire.service -t "$out/lib/systemd/user"
    install -Dm644 deploy/95-beatdropd.rules -t "$out/lib/udev/rules.d"
    install -Dm644 deploy/99-beatdropd.conf -t "$out/share/wireplumber/wireplumber.conf.d"

    wrapProgram "$out/libexec/beatdropd-ensure-config" \
      --prefix PATH : ${
        lib.makeBinPath [
          coreutils
          gnugrep
          gnused
          util-linux
          systemd
        ]
      }
  '';

  meta = {
    inherit (cargo.package) description;
    homepage = "https://github.com/GravityLinux/beatdropd";
    license = lib.licenses.gpl2Plus;
    platforms = lib.platforms.linux;
    mainProgram = "beatdropd";
  };
}
