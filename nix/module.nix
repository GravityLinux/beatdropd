{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.beatdropd;
in
{
  options.services.beatdropd = {
    enable = lib.mkEnableOption "beatdropd, the speaker safety and tuning daemon for Apple Silicon Macs";

    package = lib.mkPackageOption pkgs "beatdropd" { };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = config.services.pipewire.enable && config.services.pipewire.wireplumber.enable;
        message = "services.beatdropd needs services.pipewire with WirePlumber.";
      }
    ];

    systemd.packages = [ cfg.package ];
    # NixOS ignores the presets other distributions use to enable these.
    systemd.services.beatdropd.wantedBy = [ "multi-user.target" ];
    systemd.services.beatdropd-setup.wantedBy = [ "multi-user.target" ];
    systemd.services.beatdropd-setup-online.wantedBy = [ "multi-user.target" ];
    systemd.user.services.beatdropd-pipewire.wantedBy = [ "pipewire.service" ];

    services.udev.packages = [ cfg.package ];
    # Hides the raw speaker nodes that beatdropd owns.
    services.pipewire.wireplumber.configPackages = [ cfg.package ];

    # As deploy/beatdropd.sysusers.
    users.users.beatdropd = {
      isSystemUser = true;
      group = "beatdropd";
      extraGroups = [ "audio" ];
      home = "/var/lib/beatdropd";
      description = "Gravity Speaker Protection Daemon";
    };
    users.groups.beatdropd = { };
  };
}
