using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim.Scheduler
{
    public class LambdaLRScheduler : LRScheduler
    {
        private Func<double, double> lambda;
        public LambdaLRScheduler(Optimizer _optim, Func<double, double> _lambda) :base(_optim)
        {
            lambda = _lambda;
        }
        public override void step()
        {
            epoch++;
            optim.lr = initialLR*lambda(epoch);
        }
    }
}
