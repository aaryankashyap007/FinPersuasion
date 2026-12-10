import unittest
from finpersuasion.dataset import validate,vector,LABELS
from acquisition.turns import make_turns,assign_roles
from annotation.annotate import check
class CoreTests(unittest.TestCase):
    def test_encoding(self):
        r=dict(episode_id='SYNTHETIC',turn_id=1,speaker='host',section='interview',text='You could save.',labels=['direct_address'],uncertain_labels=['hedging'],advice=1,split='train',evidence=[dict(label='direct_address',start=0,end=3,text='You')]);self.assertEqual(validate([r],strict=False),1);self.assertEqual(vector(r)[LABELS.index('hedging')],-1);self.assertEqual(vector(r)[LABELS.index('direct_address')],1);self.assertEqual(vector(r)[LABELS.index('empathy')],0);self.assertEqual(check(r,r),r)
    def test_turns(self):
        rows=make_turns([dict(speaker='SPEAKER_00',start=0,end=1,text='Hello'),dict(speaker='SPEAKER_00',start=2,end=3,text='again'),dict(speaker='SPEAKER_01',start=3,end=4,text='Yes')]);self.assertEqual(len(rows),2);self.assertEqual(assign_roles(rows,'demo')[0],'SPEAKER_00')
if __name__=='__main__':unittest.main()
