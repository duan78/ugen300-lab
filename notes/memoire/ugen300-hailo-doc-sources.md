---
name: ugen300-hailo-doc-sources
description: The official ASUS UGen300 and Hailo-10H documentation links Arnaud
  supplied (2026-12-15) to rely on when the UGen300 bench or setup needs
  relaunching or debugging
metadata:
  node_type: memory
  type: reference
  originSessionId: sess_eaddaad9-11f7-4350-a270-ce153c8b26ad
---

Links Arnaud gave on 2026-12-15 ("si besoin relance en prenant en compte ces docs") for the UGen300 / Hailo-10H work:

**ASUS (UGen300)**
- Product: https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/
- Support (manuals, drivers): https://www.asus.com/ch-fr/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_manual?model2Name=UGen300-USB-8G
- GitHub org: https://github.com/Asus-UGen-Series
- Windows demos: https://github.com/Asus-UGen-Series/UGen300-Series-11-Ready-to-run-AI-Demos-for-Windows (code in https://github.com/erp0917-stack/ugen300-demos)
- Windows demo guide: https://github.com/Asus-UGen-Series/UGen300-Demo-Package-Windows-User-Guide
- UGen Utility: https://github.com/Asus-UGen-Series/Ugen-Utility
- OpenClaw edge monitor: https://github.com/Asus-UGen-Series/ugen300-openclaw-edge-remote-monitor

**Hailo SDK / ecosystem (Hailo-10H)**
- Developer Zone: https://hailo.ai/developer-zone/
- Model Zoo: https://github.com/hailo-ai/hailo_model_zoo and its HAILO10H model lists, e.g. https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_classification.rst
- GenAI Model Zoo: https://github.com/hailo-ai/hailo_model_zoo_genai and https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst
- Hailo apps: https://github.com/hailo-ai/hailo-apps, GenAI apps README https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/README.md, Hailo-Ollama README https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/gen_ai_apps/hailo_ollama/README.md
- TAPPAS: https://github.com/hailo-ai/tappas

**Community / early adopters**
- Forum: https://community.hailo.ai/ and the hailo10h tag https://community.hailo.ai/tag/hailo10h/73
- https://community.hailo.ai/t/hailo-10h-on-home-assistant-edge-ai-home-automation/19082
- https://github.com/mikehailodev/operating-system/tree/feature/hailort-package
- https://github.com/msorenss/hailo-frigate-standalone
- https://github.com/defilantech/LLMKube/issues/2522
- https://github.com/blakeblackshear/frigate/discussions/24687

Already downloaded locally: ASUS demo guide, quick start and user manual PDFs in `_dl/asus_docs/` (the Windows demo guide only validates HailoRT 5.3.2 + the "Hailo USB FW Update" GUI).

Related: [[ugen300-usb-setup-facts]].
