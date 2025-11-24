using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim.Scheduler
{
    public class StepLRScheduler : LRScheduler
    {

        private int step_size;
        private double gamma;
        public StepLRScheduler(Optimizer _optim, int _step_size=5, double _gamma=0.1) : base(_optim)
        {
            step_size = _step_size;
            gamma = _gamma;
        }

        public override void step()
        {
            epoch++;
            if (epoch % step_size == 0) optim.lr *= gamma;
        }
    }
}
