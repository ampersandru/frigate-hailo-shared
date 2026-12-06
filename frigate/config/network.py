from pydantic import Field, field_validator, model_validator

from frigate.util.hailo_service import parse_service_address

from .base import FrigateBaseModel

__all__ = ["IPv6Config", "ListenConfig", "NetworkingConfig"]


def parse_listen_port(value: int | str) -> int:
    """Return the port number from a bare port or an "address:port" value."""
    if isinstance(value, str):
        return int(value.split(":")[-1])

    return value


class IPv6Config(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable IPv6",
        description="Enable IPv6 support for Frigate services (API and UI) where applicable.",
    )


class ListenConfig(FrigateBaseModel):
    internal: int | str = Field(
        default=5000,
        title="Internal port",
        description="Internal listening port for Frigate (default 5000).",
    )
    external: int | str = Field(
        default=8971,
        title="External port",
        description="External listening port for Frigate (default 8971).",
    )

    @property
    def internal_port(self) -> int:
        return parse_listen_port(self.internal)

    @property
    def external_port(self) -> int:
        return parse_listen_port(self.external)

    @model_validator(mode="after")
    def validate_distinct_ports(self) -> "ListenConfig":
        if self.internal_port == self.external_port:
            raise ValueError("internal and external must listen on different ports")

        return self


class NetworkingConfig(FrigateBaseModel):
    hailo_service_address: str = Field(
        default="",
        title="External HailoRT service address",
        description="Leave blank to run built-in HailoRT MPS. Set host:port, for example hailort-service:50051, to disable the built-in daemon and use an external native service. Switching modes requires a container restart and matching device mappings; changing an external address requires a Frigate restart. This is native gRPC, not HTTP.",
    )

    @field_validator("hailo_service_address")
    @classmethod
    def validate_hailo_address(cls, value: str) -> str:
        if value:
            parse_service_address(value)
        return value

    ipv6: IPv6Config = Field(
        default_factory=IPv6Config,
        title="IPv6 configuration",
        description="IPv6-specific settings for Frigate network services.",
    )
    listen: ListenConfig = Field(
        default_factory=ListenConfig,
        title="Listening ports configuration",
        description="Configuration for internal and external listening ports. This is for advanced users. For the majority of use cases it's recommended to change the ports section of your Docker compose file.",
    )
