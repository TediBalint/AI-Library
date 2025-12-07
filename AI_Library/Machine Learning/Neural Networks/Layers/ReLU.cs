using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
    public class ReLU : ILayer
    {
        public List<Value> Forward(List<Value> x)
        {
            return Functional.ReLU(x);
        }

        public List<Value> Parameters()
        {
            return new List<Value>();
        }
    }
}
