import unittest
from digital_seed.dandi_integrity import compare

class IntegrityTests(unittest.TestCase):
    def test_authoritative_match(self):
        a=dict(path="sub-1/file.nwb",size=12,sha256="a"*64)
        b=dict(path=a["path"],contentSize=12,digest={"dandi:sha2-256":"a"*64})
        self.assertEqual(compare(a,b),"match")
        self.assertEqual(compare(a,dict(b,contentSize=11)),"metadata_mismatch")
        self.assertEqual(compare(a,dict(b,digest={"dandi:sha2-256":"b"*64})),"hash_mismatch")
        self.assertEqual(compare(a,dict(b,digest={})),"missing_authoritative_sha256")
        self.assertEqual(compare(a,dict(b,digest={"dandi:sha2-256":"invalid"})),"missing_authoritative_sha256")
