# Source and license

This distribution retains the [GNU Affero General Public License, version 3](LICENSE) from the research project.

YOLO-GQ uses [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.4.56) as an installed dependency. The graph builder, stride initialization and predictor in [model.py](yolo_gq/model.py) adapt the Ultralytics detection pipeline. The upstream source and license notices remain with that dependency.

The custom SQSFEB, LCGA, HFFE and multi-attribute head code comes from the YOLO-GQ research implementation. The standalone package resolves the nano-scale graph, isolates the required layers, keeps historical checkpoint keys and adds command-line entry points, attribute summaries and tests.
