"""Reporting utilities for experiment tracking."""

from .runtime import console

class ReportGenerator:
    def __init__(self, report_file):
        self.report_file = report_file
        self.sections = []

    def add_section(self, title, content=""):
        separator = "=" * 80
        self.sections.append(f"\n{separator}")
        self.sections.append(f"{title.center(80)}")
        self.sections.append(separator)
        if content:
            self.sections.append(content)

    def add_content(self, content):
        self.sections.append(content)

    def add_subsection(self, title):
        self.sections.append(f"\n{'-' * 80}")
        self.sections.append(f"  {title}")
        self.sections.append("-" * 80)

    def add_table(self, headers, rows, title=None):
        if title:
            self.add_subsection(title)

        col_widths = [
            max(len(str(h)), max(len(str(row[i])) for row in rows))
            for i, h in enumerate(headers)
        ]

        def format_row(row):
            return " | ".join(
                str(item).ljust(col_widths[i]) for i, item in enumerate(row)
            )

        self.add_content(format_row(headers))
        self.add_content("-" * (sum(col_widths) + 3 * (len(headers) - 1)))
        for row in rows:
            self.add_content(format_row(row))

    def save(self):
        with open(self.report_file, "w", encoding="utf-8") as f:
            f.write("\n".join(self.sections))
        console.print(
            f"\n✅ [green]Report saved:[/green] [cyan]{self.report_file}[/cyan]"
        )

