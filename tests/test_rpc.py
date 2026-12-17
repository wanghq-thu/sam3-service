import unittest
import socket
import grpc
import numpy as np
from sam3_service import SAM3Client, api_pb2 as pb
from sam3_service.backend import DemoBackend
from sam3_service.server import make_server


class TestLoopback(unittest.TestCase):
    def setUp(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server, port = make_server(DemoBackend(), port=port, max_frames=4)
        server.start()
        self.addCleanup(lambda: server.stop(0).wait(3))
        self.c = self.enter_client(port)
        self.im = np.zeros((40, 70, 3), np.uint8)
        self.im[7:20, 12:24] = 255
        self.mask = self.im[:, :, 0] > 0

    def enter_client(self, port):
        c = SAM3Client(f"127.0.0.1:{port}")
        self.addCleanup(c.channel.close)
        return c

    def test_detect(self):
        r = self.c.detect(self.im, "book", frame_id=76)
        self.assertEqual(r.frame_id, 76)
        self.assertEqual(r.objects[0].box, (12, 7, 24, 20))
        np.testing.assert_array_equal(r.objects[0].mask, self.mask)

    def test_empty(self):
        self.assertEqual(self.c.detect(self.im * 0, "book").objects, [])

    def test_seeded_stream_and_isolation(self):
        replies = list(
            self.c.track(
                [(100, self.im), (103, self.im)], {8: self.mask, 9: ~self.mask}
            )
        )
        self.assertEqual([r.frame_id for r in replies], [100, 103])
        for r in replies:
            self.assertEqual([o.object_id for o in r.objects], [8, 9])
            np.testing.assert_array_equal(r.objects[1].mask, ~self.mask)
        new = list(self.c.track([(0, self.im)], {11: ~self.mask}))[0]
        self.assertEqual([o.object_id for o in new.objects], [11])
        np.testing.assert_array_equal(new.objects[0].mask, ~self.mask)

    def invalid(self, call):
        with self.assertRaises(grpc.RpcError) as err:
            call()
        self.assertEqual(err.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

    def test_invalid_image_and_prompt(self):
        self.invalid(lambda: self.c.detect(b"oops", "test"))
        self.invalid(lambda: self.c.detect(self.im, " "))
        self.invalid(lambda: self.c.detect(self.im, "book", threshold=1.2))

    def test_reject_bad_streams(self):
        f = (7, self.im)
        for frames, seeds in [
            ([], {}),
            ([f], {}),
            ([f], {0: self.mask}),
            ([f], {1: self.mask[:10]}),
            ([f], {1: self.mask * 0}),
            ([f, f], {1: self.mask}),
            ([f, (9, self.im[:10])], {1: self.mask}),
        ]:
            self.invalid(lambda: list(self.c.track(frames, seeds)))
        self.invalid(
            lambda: list(self.c.stub.Track(iter([pb.TrackRequest()]), timeout=3))
        )

    def test_stream_limit(self):
        with self.assertRaises(grpc.RpcError) as err:
            list(self.c.track([(i, self.im) for i in range(5)], {1: self.mask}))
        self.assertEqual(err.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
