"""Bibliographic registries: the only way a paper enters the system besides a human.

A registry client is a tool. It turns a planned query into requests, keeps the pages as it
read them (parsed JSON for OpenAlex, the decoded text for arXiv, with the request addresses;
``literature.run_search`` stores them, so the stored file is not the bytes received) and
maps each returned work to a ``bibliographic_record``. It never decides
what is relevant and never fills a gap from anything but the response.
"""
