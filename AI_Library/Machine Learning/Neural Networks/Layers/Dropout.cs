using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
    public class Dropout : ILayer
    {
        private double p;
        public bool is_train;
        public Dropout(double _p)
        {
            p = _p;
            Debug.Assert(p >= 0 && p <= 1, $"Dropout probability {p} must be between 0 and 1");
        }
        public List<Value> Forward(List<Value> x)
        {
            if (is_train)
            {
                double mult = 1.0 / (1 - p);
                List<Value> output = new List<Value>(x.Count);
                for (int i = 0; i < x.Count; i++)
                {
                    if (RandomGen.rand.NextDouble() < p) output.Add(0);
                    else output.Add(x[i] * mult);
                }
                return output;
            }
            return x;
            //else return Functional.Identity(x);
        }
        public List<Value> Parameters()
        {
            return new List<Value>();
        }
    }
}
