using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim
{
    public abstract class LRScheduler
    {
        protected double initialLR;
        protected Optimizer optim;
        protected int epoch = 0;
        public abstract void step();
        public double GetLr() => optim.lr;
        public double GetInitialLR => initialLR;
        public LRScheduler(Optimizer _optim)
        {
            optim = _optim;
            initialLR = optim.lr;
        }
    }
}
