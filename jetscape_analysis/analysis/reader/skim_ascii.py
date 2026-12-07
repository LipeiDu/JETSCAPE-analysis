"""Skim a large ascii output file and split into smaller compressed files.

.. codeauthor:: James Mulligan <james.mulligan@berkeley.edu>, LBL/UCB
.. codeauthor:: Raymond Ehlers <raymond.ehlers@cern.ch>, LBL/UCB
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from jetscape_analysis.analysis.reader import parse_ascii, parse_qn_vector
from jetscape_analysis.base import common_base, helpers

logger = logging.getLogger(__name__)


class SkimAscii(common_base.CommonBase):
    """Steering classic for skimming an ASCII file to parquet."""

    def __init__(
        self,
        input_file: Path,
        output_dir: Path,
        events_per_chunk: int = 50000,
        centrality_value_to_inject: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_file = input_file
        self.output_dir = output_dir

        self.event_id: int = 0
        self.events_per_chunk = events_per_chunk
        self.centrality_value_to_inject = centrality_value_to_inject

    def skim(self) -> None:
        """Main processing function for a single ASCII file."""
        # The parser writes out a parquet file containing the ASCII events,
        # reformatted and compressed.
        parse_ascii.parse_to_parquet(
            base_output_filename=self.output_dir,
            input_filename=self.input_file,
            events_per_chunk=self.events_per_chunk,
            centrality_value_to_inject=self.centrality_value_to_inject,
        )
        self.skim_qn_vector()

    def skim_qn_vector(self) -> None:
        """Write the Qn-vector sidecar if the job also produced a Qn-vector file.

        The JETSCAPE Qn writer sits next to the final state hadrons with ``QnVector`` in place of
        ``final_state_hadrons`` in the name (e.g. ``..._QnVector.dat``). The sidecar gets the same
        substitution and the same chunking, so the analyzer can find it from the hadron file name.
        """
        label = "final_state_hadrons"
        if label not in self.input_file.name or label not in Path(self.output_dir).name:
            return
        qn_input = self.input_file.with_name("QnVector".join(self.input_file.name.rsplit(label, 1)))
        if not qn_input.exists():
            return
        output_dir = Path(self.output_dir)
        qn_output = output_dir.with_name("QnVector".join(output_dir.name.rsplit(label, 1)))
        logger.info(f"Skimming Qn vectors from {qn_input} to {qn_output}")
        parse_qn_vector.parse_to_parquet(
            base_output_filename=qn_output,
            input_filename=qn_input,
            events_per_chunk=self.events_per_chunk,
        )


if __name__ == "__main__":
    # Setup
    helpers.setup_logging(level=logging.INFO)

    # Define arguments
    parser = argparse.ArgumentParser(description="Convert (skim) ASCII output files to parquet")
    parser.add_argument(
        "-i",
        "--inputFile",
        action="store",
        type=Path,
        metavar="inputDir",
        default=Path("/home/jetscape-user/JETSCAPE-analysis/test.out"),
        help="Input directory containing JETSCAPE output files",
    )
    parser.add_argument(
        "-o",
        "--outputDir",
        action="store",
        type=Path,
        metavar="outputDir",
        default=Path("/home/jetscape-user/JETSCAPE-analysis/TestOutput.parquet"),
        help="Output directory and filename template for output to be written to",
    )
    parser.add_argument(
        "-n",
        "--nEventsPerFile",
        action="store",
        type=int,
        metavar="nEventsPerFile",
        default=50000,
        help="Number of events to store in each parquet file",
    )
    parser.add_argument(
        "--inject-centrality",
        action="store",
        type=float,
        metavar="centrality",
        default=None,
        help="Set a fixed centrality value for each event. This should be used rarely, and is only allowed for use with the hybrid model.",
    )

    # Parse the arguments
    args = parser.parse_args()

    # If invalid inputDir is given, exit
    if not args.inputFile.exists():
        _msg = f'File "{args.inputFile}" does not exist! Exiting!'
        raise RuntimeError(_msg)

    analysis = SkimAscii(
        input_file=args.inputFile,
        output_dir=args.outputDir,
        events_per_chunk=args.nEventsPerFile,
        centrality_value_to_inject=args.inject_centrality,
    )
    try:
        analysis.skim()
    except Exception as e:
        logger.exception(e)
        sys.exit(1)
