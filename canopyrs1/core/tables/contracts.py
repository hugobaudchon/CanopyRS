"""What a pipeline step needs from its tables (a Need), and what a table offers (a Schema)."""

from dataclasses import dataclass, field


@dataclass
class Schema:
    """What a table offers: its columns with values, and whether its geometry is in a CRS (None if
    unknown, which isn't checked)."""

    columns: set[str] = field(default_factory=set)
    has_crs: bool | None = None


@dataclass(frozen=True)
class Need:
    """What a step needs from one of its tables, or promises for one it makes: a table of
    ``data_type`` with every column in ``columns``, and, if given, geometry in a CRS or not
    (``has_crs``). Objects on tiles, or with crops, are asked for by their column: ``tile_id`` or
    ``crop_id``."""

    data_type: type
    columns: tuple[str, ...] = ()
    has_crs: bool | None = None

    def check(self, schema: Schema) -> list[str]:
        """Return why ``schema`` doesn't meet this need, as a list of short sentences, one per
        problem ("Objects must have the column crop_id"). Returns an empty list if it
        does."""
        name = self.data_type.__name__
        errors = []

        missing_columns = [column for column in self.columns if column not in schema.columns]
        if missing_columns:
            noun = "column" if len(missing_columns) == 1 else "columns"
            errors.append(f"{name} must have the {noun} {', '.join(missing_columns)}")

        if self.has_crs is not None and schema.has_crs is not None:
            if schema.has_crs != self.has_crs:
                where = "a CRS" if self.has_crs else "pixel coordinates"
                errors.append(f"{name} must have their geometry in {where}")

        return errors
